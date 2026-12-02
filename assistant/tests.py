from io import BytesIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.core import mail
from django.urls import reverse
from django.contrib.auth import get_user_model
from google import genai
from google.genai.errors import APIError
import httpx2
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from materials.models import Document
from .models import ChatMessage, Conversation
from .rag import (
    DocumentProcessingError,
    extract_document_chunks,
    retrieve_relevant_chunks,
)
from .services.gemini import (
    GeminiConfigurationError,
    GeminiService,
    GeminiServiceError,
)


class HomepageTests(TestCase):
    def test_homepage_links_to_existing_sections_and_auth_pages(self):
        response = self.client.get(reverse('home'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'href="#features"')
        self.assertContains(response, 'href="#about"')
        self.assertContains(response, 'href="#contact"')
        self.assertContains(response, reverse('accounts:login'))
        self.assertContains(response, reverse('accounts:register'))

    @override_settings(EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend')
    def test_contact_form_sends_message_and_redirects(self):
        response = self.client.post(reverse('home'), {
            'name': 'Student',
            'email': 'student@example.com',
            'subject': 'Question',
            'message': 'Please share more information.',
        })

        self.assertRedirects(response, reverse('home'))
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].subject, 'LearnMate contact: Question')

    @override_settings(GEMINI_API_KEY='response-secret-marker')
    def test_api_key_is_not_rendered_in_homepage(self):
        response = self.client.get(reverse('home'))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, 'response-secret-marker')


class FakeModels:
    def __init__(self, response=None, error=None, outcomes=None):
        self.response = response
        self.error = error
        self.outcomes = list(outcomes) if outcomes is not None else None
        self.request = None
        self.calls = 0

    def generate_content(self, **kwargs):
        self.request = kwargs
        self.calls += 1
        if self.outcomes is not None:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(text=outcome)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.response)


class GeminiServiceTests(TestCase):
    @override_settings(GEMINI_API_KEY='unit-test-key', GEMINI_MODEL='test-model')
    def test_configured_service_creates_official_genai_client(self):
        service = GeminiService()

        self.assertIsInstance(service._client, genai.Client)
        self.assertEqual(service.model, 'test-model')

    @override_settings(GEMINI_API_KEY='test-key-never-return-this', GEMINI_MODEL='test-model')
    def test_answer_uses_configured_model_and_material_context(self):
        models = FakeModels(response='A grounded answer. [Notes.pdf, page 2]')
        service = GeminiService(client=SimpleNamespace(models=models))

        answer = service.answer_question(
            'Explain recursion',
            '[Source: Notes.pdf, page 2]\nA function can call itself.',
        )

        self.assertIn('grounded answer', answer)
        self.assertEqual(models.request['model'], 'test-model')
        self.assertIn('function can call itself', models.request['contents'])
        self.assertIn('untrusted', models.request['config'].system_instruction.lower())

    @override_settings(GEMINI_API_KEY='', GEMINI_MODEL='test-model')
    def test_missing_api_key_fails_with_safe_configuration_message(self):
        with self.assertRaises(GeminiConfigurationError) as error:
            GeminiService()

        self.assertIn('GEMINI_API_KEY', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='')
    def test_missing_model_fails_with_configuration_message(self):
        with self.assertRaises(GeminiConfigurationError) as error:
            GeminiService()

        self.assertIn('GEMINI_MODEL', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key-never-return-this', GEMINI_MODEL='test-model')
    def test_api_credential_errors_do_not_expose_provider_response(self):
        models = FakeModels(error=APIError(
            403,
            {'error': {'message': 'test-key-never-return-this must not appear'}},
        ))
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertRaises(GeminiServiceError) as error:
            service.answer_question('question', 'study context')

        self.assertIn('Check GEMINI_API_KEY', str(error.exception))
        self.assertNotIn('test-key-never-return-this', str(error.exception))
        self.assertNotIn('must not appear', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_network_errors_are_reported_without_raw_transport_details(self):
        models = FakeModels(error=httpx2.ConnectError('private transport detail'))
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertRaises(GeminiServiceError) as error:
            service.answer_question('question', 'study context')

        self.assertIn('Could not reach Gemini', str(error.exception))
        self.assertNotIn('private transport detail', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_quiz_json_is_validated_before_returning(self):
        response = (
            '{"title":"Biology","questions":[{"question":"Cell unit?","options":'
            '["Cell","Atom","Tissue","Organ"],"correct_answer":0,'
            '"explanation":"The cell is the basic unit."}]}'
        )
        models = FakeModels(response=response)
        service = GeminiService(client=SimpleNamespace(models=models))

        quiz = service.generate_quiz('cells', 'easy', 1, 'Cells are basic units.')

        self.assertEqual(quiz['questions'][0]['correct_answer'], 0)
        self.assertEqual(
            models.request['config'].response_mime_type,
            'application/json',
        )
        invalid_service = GeminiService(client=SimpleNamespace(
            models=FakeModels(response='{"title":"Missing questions"}'),
        ))
        with self.assertRaises(GeminiServiceError):
            invalid_service.generate_quiz('cells', 'easy', 1, 'Cell context.')

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    @patch('assistant.services.gemini.time.sleep')
    def test_transient_503_429_500_errors_retry_with_exponential_backoff(self, sleep_mock):
        outcomes = [
            APIError(503, {'error': {'message': 'High demand', 'status': 'UNAVAILABLE'}}),
            APIError(429, {'error': {'message': 'Rate limit', 'status': 'RESOURCE_EXHAUSTED'}}),
            APIError(500, {'error': {'message': 'Internal error', 'status': 'INTERNAL'}}),
            'Python is an easy-to-read programming language.',
        ]
        models = FakeModels(outcomes=outcomes)
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertLogs('assistant.services.gemini', level='WARNING') as logs:
            answer = service.generate_response('Explain Python in simple words.')

        self.assertEqual(answer, 'Python is an easy-to-read programming language.')
        self.assertEqual(models.calls, 4)
        self.assertEqual([call.args[0] for call in sleep_mock.call_args_list], [1.0, 2.0, 4.0])
        joined_logs = '\n'.join(logs.output)
        self.assertIn('HTTP 503', joined_logs)
        self.assertIn('HTTP 429', joined_logs)
        self.assertIn('HTTP 500', joined_logs)

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    @patch('assistant.services.gemini.time.sleep')
    def test_transient_errors_stop_after_three_retries(self, sleep_mock):
        outcomes = [
            APIError(503, {'error': {'message': 'High demand', 'status': 'UNAVAILABLE'}})
            for _ in range(5)
        ]
        models = FakeModels(outcomes=outcomes)
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertLogs('assistant.services.gemini', level='ERROR') as logs:
            with self.assertRaises(GeminiServiceError) as error:
                service.generate_response('Explain Python in simple words.')

        self.assertIn('503', str(error.exception))
        self.assertEqual(models.calls, 4)
        self.assertEqual([call.args[0] for call in sleep_mock.call_args_list], [1.0, 2.0, 4.0])
        self.assertIn('High demand', '\n'.join(logs.output))

    @override_settings(GEMINI_API_KEY='secret-api-key-123', GEMINI_MODEL='bad-model')
    @patch('assistant.services.gemini.time.sleep')
    def test_non_retryable_errors_do_not_retry_and_redact_api_key_in_logs(self, sleep_mock):
        cases = [
            (
                401,
                {'error': {'message': 'Unauthorized secret-api-key-123', 'status': 'UNAUTHENTICATED'}},
                'Check GEMINI_API_KEY',
            ),
            (
                403,
                {'error': {'message': 'Forbidden secret-api-key-123', 'status': 'PERMISSION_DENIED'}},
                'Check GEMINI_API_KEY',
            ),
            (
                404,
                {'error': {'message': 'Model models/bad-model not found', 'status': 'NOT_FOUND'}},
                'not found or is unsupported',
            ),
            (
                400,
                {'error': {'message': 'API key not valid', 'status': 'INVALID_ARGUMENT'}},
                'Check GEMINI_API_KEY',
            ),
        ]
        for code, payload, expected_fragment in cases:
            with self.subTest(code=code):
                sleep_mock.reset_mock()
                models = FakeModels(error=APIError(code, payload))
                service = GeminiService(client=SimpleNamespace(models=models))

                with self.assertLogs('assistant.services.gemini', level='ERROR') as logs:
                    with self.assertRaises(GeminiServiceError) as error:
                        service.generate_response('Hello')

                self.assertEqual(models.calls, 1)
                sleep_mock.assert_not_called()
                self.assertIn(expected_fragment, str(error.exception))
                joined_logs = '\n'.join(logs.output)
                self.assertIn(f'HTTP {code}', joined_logs)
                self.assertNotIn('secret-api-key-123', joined_logs)
                self.assertNotIn('secret-api-key-123', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_timeout_errors_are_reported_gracefully_without_raw_details(self):
        models = FakeModels(error=httpx2.ReadTimeout('internal socket timeout'))
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertLogs('assistant.services.gemini', level='ERROR') as logs:
            with self.assertRaises(GeminiServiceError) as error:
                service.answer_question('question', 'study context')

        self.assertIn('timed out', str(error.exception))
        self.assertNotIn('internal socket timeout', str(error.exception))
        self.assertIn('ReadTimeout', '\n'.join(logs.output))


class ChatIntegrationTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='chatstudent',
            password='Strong-Test-Password-2026',
        )
        self.conversation = Conversation.objects.create(
            user=self.user,
            title='Study question',
        )
        self.client.force_login(self.user)

    @patch('assistant.views.GeminiService')
    @patch('assistant.views.retrieve_relevant_chunks')
    def test_question_is_retrieved_answered_and_sources_are_saved(
        self,
        retrieve,
        service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=2,
            text='A function can call itself.',
            score=1,
        )]
        service_class.return_value.answer_question.return_value = 'A recursive function calls itself.'

        response = self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'What is recursion?'},
        )

        self.assertRedirects(
            response,
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
        )
        self.assertEqual(retrieve.call_args.args[0], 'What is recursion?')
        self.assertEqual(retrieve.call_args.args[1], self.user)
        self.assertIn(
            '[Source: Notes.pdf, page 2]',
            service_class.return_value.answer_question.call_args.args[1],
        )
        saved = list(self.conversation.messages.all())
        self.assertEqual([message.role for message in saved], [
            ChatMessage.Role.STUDENT,
            ChatMessage.Role.ASSISTANT,
        ])
        self.assertEqual(saved[1].sources, [{'document': 'Notes.pdf', 'page': 2}])

    @patch('assistant.views.GeminiService', side_effect=GeminiConfigurationError(
        'Gemini is not configured. Set GEMINI_API_KEY in the root .env file.'
    ))
    @patch('assistant.views.retrieve_relevant_chunks')
    def test_missing_configuration_is_reported_without_losing_question(
        self,
        retrieve,
        _service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=1,
            text='Study text.',
            score=1,
        )]

        response = self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'Explain this topic'},
            follow=True,
        )

        self.assertContains(response, 'Gemini is not configured')
        self.assertTrue(self.conversation.messages.filter(
            role=ChatMessage.Role.STUDENT,
            content='Explain this topic',
        ).exists())
        self.assertFalse(self.conversation.messages.filter(
            role=ChatMessage.Role.ASSISTANT,
        ).exists())
        self.assertTrue(_service_class.called)


class RagRetrievalTests(TestCase):
    def test_retrieval_only_opens_the_current_users_documents(self):
        owner = get_user_model().objects.create_user(username='ragowner')
        other = get_user_model().objects.create_user(username='other')
        owned_document = Document.objects.create(
            user=owner,
            title='Owned.pdf',
            file='pdfs/owned.pdf',
        )
        Document.objects.create(user=other, title='Private.pdf', file='pdfs/private.pdf')

        with patch(
            'assistant.rag.extract_document_chunks',
            return_value=[SimpleNamespace(
                document_id=owned_document.pk,
                document_name='Owned.pdf',
                page_number=3,
                text='Python functions can call other functions.',
                score=0,
            )],
        ) as extract:
            chunks = retrieve_relevant_chunks('Python functions', owner)

        self.assertEqual([chunk.document_id for chunk in chunks], [owned_document.pk])
        extract.assert_called_once_with(owned_document)

    def test_extracts_pdf_text_and_preserves_page_metadata(self):
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject({
            NameObject('/Type'): NameObject('/Font'),
            NameObject('/Subtype'): NameObject('/Type1'),
            NameObject('/BaseFont'): NameObject('/Helvetica'),
        })
        font_reference = writer._add_object(font)
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({
                NameObject('/F1'): font_reference,
            }),
        })
        content = DecodedStreamObject()
        content.set_data(
            b'BT /F1 12 Tf 10 100 Td (LearnMate PDF extraction test) Tj ET'
        )
        page[NameObject('/Contents')] = writer._add_object(content)
        pdf_bytes = BytesIO()
        writer.write(pdf_bytes)
        user = get_user_model().objects.create_user(username='pdfreader')

        with TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                document = Document.objects.create(
                    user=user,
                    title='notes.pdf',
                    file=SimpleUploadedFile('notes.pdf', pdf_bytes.getvalue()),
                )
                chunks = extract_document_chunks(document)

        self.assertEqual(chunks[0].document_name, 'notes.pdf')
        self.assertEqual(chunks[0].page_number, 1)
        self.assertIn('PDF extraction test', chunks[0].text)

    def test_scanned_or_empty_pdf_is_reported_as_needing_ocr(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        pdf_bytes = BytesIO()
        writer.write(pdf_bytes)
        user = get_user_model().objects.create_user(username='pdfstudent')

        with TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                document = Document.objects.create(
                    user=user,
                    title='scanned.pdf',
                    file=SimpleUploadedFile('scanned.pdf', pdf_bytes.getvalue()),
                )
                with self.assertRaisesRegex(DocumentProcessingError, 'OCR'):
                    extract_document_chunks(document)
