from io import BytesIO
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.core import mail
from django.urls import reverse
from django.contrib.auth import get_user_model
from google import genai
from google.genai import types
from google.genai.errors import APIError
import httpx2
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from materials.models import Document
from materials.models import DocumentChunk
from .models import ChatMessage, Conversation
from .templatetags.chat_formatting import chat_markdown
from .rag import (
    DocumentProcessingError,
    NoRelevantContextError,
    extract_document_chunks,
    index_document,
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


class ChatFormattingTests(TestCase):
    def test_chat_markdown_formats_basic_text_and_escapes_html(self):
        rendered = chat_markdown(
            '<script>alert(1)</script>\n\n## Key idea\n\n- **Important** detail'
        )

        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', rendered)
        self.assertNotIn('<script>', rendered)
        self.assertIn('<h3>Key idea</h3>', rendered)
        self.assertIn('<ul><li><strong>Important</strong> detail</li></ul>', rendered)


class FakeModels:
    def __init__(self, response=None, error=None, outcomes=None, finish_reason=None):
        self.response = response
        self.error = error
        self.outcomes = list(outcomes) if outcomes is not None else None
        self.request = None
        self.calls = 0
        self.finish_reason = finish_reason
        self.embedding_request = None
        self.embedding_calls = 0

    def generate_content(self, **kwargs):
        self.request = kwargs
        self.calls += 1
        if self.outcomes is not None:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            response_text = outcome
        elif self.error:
            raise self.error
        else:
            response_text = self.response
        candidates = (
            [SimpleNamespace(finish_reason=self.finish_reason)]
            if self.finish_reason is not None
            else None
        )
        return SimpleNamespace(text=response_text, candidates=candidates)

    def embed_content(self, **kwargs):
        self.embedding_request = kwargs
        self.embedding_calls += 1
        if self.error:
            raise self.error
        dimension = kwargs['config'].output_dimensionality
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0] + [0.0] * (dimension - 1))
                for _ in kwargs['contents']
            ],
            truncated=False,
        )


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
        self.assertNotIn('[Notes.pdf, page 2]', answer)
        self.assertEqual(models.request['model'], 'test-model')
        self.assertIn('function can call itself', models.request['contents'])
        self.assertIn('untrusted', models.request['config'].system_instruction.lower())
        self.assertIn('do not include source citations', models.request['contents'].lower())

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_answer_includes_bounded_history_and_preserves_long_markdown(self):
        long_answer = ('## Explanation\n\n' + ('Detailed explanation. ' * 600)).rstrip()
        models = FakeModels(response=long_answer)
        service = GeminiService(client=SimpleNamespace(models=models))

        answer = service.answer_question(
            'Why does it work?',
            '[Source: Notes.pdf, page 2]\nA function calls itself.',
            history=[
                {'role': 'student', 'content': 'Explain recursion.'},
                {'role': 'assistant', 'content': 'A function calls itself.'},
            ],
        )

        self.assertEqual(answer, long_answer)
        self.assertIn('Explain recursion.', models.request['contents'])
        self.assertEqual(
            models.request['config'].max_output_tokens,
            GeminiService.DEFAULT_MAX_OUTPUT_TOKENS,
        )

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_answer_verifies_and_removes_untrusted_model_citations(self):
        service = GeminiService(client=SimpleNamespace(
            models=FakeModels(response='The result is 42. [Other.pdf, page 9].'),
        ))

        with self.assertLogs('assistant.services.gemini', level='WARNING') as logs:
            answer = service.answer_question(
                'Explain this',
                '[Source: Notes.pdf, page 2]\nStudy context.',
            )

        self.assertEqual(answer, 'The result is 42.')
        self.assertIn('unverified PDF citations', '\n'.join(logs.output))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_answer_removes_verified_model_citations_for_backend_sources(self):
        service = GeminiService(client=SimpleNamespace(
            models=FakeModels(response='A grounded answer. [Notes.pdf, page 2]'),
        ))

        answer = service.answer_question(
            'Explain this',
            '[Source: Notes.pdf, page 2]\nStudy context.',
        )

        self.assertEqual(answer, 'A grounded answer.')

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_answer_does_not_return_a_citation_without_answer_text(self):
        service = GeminiService(client=SimpleNamespace(
            models=FakeModels(response='[Other.pdf, page 9]'),
        ))

        with self.assertRaisesRegex(GeminiServiceError, 'no answer text'):
            service.answer_question(
                'Explain this',
                '[Source: Notes.pdf, page 2]\nStudy context.',
            )

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_embedding_request_uses_configured_model_and_task(self):
        models = FakeModels()
        service = GeminiService(
            api_key='test-key',
            model='test-model',
            embedding_model='gemini-embedding-001',
            embedding_dimensions=3,
            client=SimpleNamespace(models=models),
        )

        vectors = service.embed_contents(
            ['Document text.', 'Query text.'],
            task_type='RETRIEVAL_QUERY',
        )

        self.assertEqual(vectors, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual(models.embedding_calls, 1)
        self.assertEqual(
            models.embedding_request['model'],
            'gemini-embedding-001',
        )
        self.assertEqual(
            models.embedding_request['config'].task_type,
            'RETRIEVAL_QUERY',
        )
        self.assertEqual(
            models.embedding_request['config'].output_dimensionality,
            3,
        )

    @override_settings(
        GEMINI_API_KEY='test-key',
        GEMINI_MODEL='test-model',
        GEMINI_EMBEDDING_MODEL='gemini-embedding-001',
    )
    def test_embedding_request_error_points_to_embedding_configuration(self):
        models = FakeModels(error=APIError(
            400,
            {'error': {'message': 'Invalid embedding request', 'status': 'INVALID_ARGUMENT'}},
        ))
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertRaises(GeminiServiceError) as error:
            service.embed_contents(['A document chunk.'], task_type='RETRIEVAL_DOCUMENT')

        self.assertIn('GEMINI_EMBEDDING_MODEL', str(error.exception))
        self.assertNotIn('GEMINI_MODEL', str(error.exception))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_response_truncation_is_reported_instead_of_silently_saved(self):
        models = FakeModels(
            response='Partial response',
            finish_reason=types.FinishReason.MAX_TOKENS,
        )
        service = GeminiService(client=SimpleNamespace(models=models))

        with self.assertRaisesRegex(GeminiServiceError, 'response length limit'):
            service.generate_response('Write a long explanation.')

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
    def test_quiz_generation_batches_small_and_100_plus_question_counts(self):
        def quiz_response(first_index, count):
            return json.dumps({
                'title': 'Biology',
                'questions': [
                    {
                        'question': f'What does concept {index} explain?',
                        'options': [
                            f'Correct fact {index}',
                            f'Distractor A {index}',
                            f'Distractor B {index}',
                            f'Distractor C {index}',
                        ],
                        'correct_answer': 0,
                        'explanation': f'The source explains concept {index}.',
                    }
                    for index in range(first_index, first_index + count)
                ],
            })

        for requested_count in (10, 20, 50, 100, 125):
            with self.subTest(requested_count=requested_count):
                responses = []
                first_index = 1
                while first_index <= requested_count:
                    batch_count = min(
                        10,
                        requested_count - first_index + 1,
                    )
                    responses.append(quiz_response(first_index, batch_count))
                    first_index += batch_count
                models = FakeModels(outcomes=responses)
                service = GeminiService(client=SimpleNamespace(models=models))

                quiz = service.generate_quiz(
                    'cells',
                    'easy',
                    requested_count,
                    'Cells are described in the source material.',
                )

                questions = quiz['questions']
                self.assertEqual(len(questions), requested_count)
                self.assertEqual(
                    len({question['question'].casefold() for question in questions}),
                    requested_count,
                )
                self.assertEqual(models.calls, len(responses))

    @override_settings(GEMINI_API_KEY='test-key', GEMINI_MODEL='test-model')
    def test_quiz_generation_retries_a_batch_with_cross_batch_duplicates(self):
        def quiz_response(indices):
            return json.dumps({
                'title': 'Biology',
                'questions': [
                    {
                        'question': f'What does concept {index} explain?',
                        'options': [
                            f'Correct fact {index}',
                            f'Distractor A {index}',
                            f'Distractor B {index}',
                            f'Distractor C {index}',
                        ],
                        'correct_answer': 0,
                        'explanation': f'The source explains concept {index}.',
                    }
                    for index in indices
                ],
            })

        models = FakeModels(outcomes=[
            quiz_response(range(1, 11)),
            quiz_response([1, *range(11, 20)]),
            quiz_response(range(20, 30)),
        ])
        service = GeminiService(client=SimpleNamespace(models=models))

        quiz = service.generate_quiz(
            'cells',
            'easy',
            20,
            'Cells are described in the source material.',
        )

        question_texts = [question['question'] for question in quiz['questions']]
        self.assertEqual(len(question_texts), 20)
        self.assertEqual(len({question.casefold() for question in question_texts}), 20)
        self.assertEqual(models.calls, 3)
        self.assertIn('What does concept 1 explain?', models.request['contents'])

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

    def test_new_chat_creates_an_independent_conversation(self):
        response = self.client.post(reverse('assistant:conversation_list'))

        conversation = Conversation.objects.get(user=self.user, title='New conversation')
        self.assertRedirects(
            response,
            reverse('assistant:conversation_detail', args=[conversation.pk]),
        )
        self.assertEqual(conversation.messages.count(), 0)

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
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

    @patch('assistant.services.chat.GeminiService', side_effect=GeminiConfigurationError(
        'Gemini is not configured. Set GEMINI_API_KEY in the root .env file.'
    ))
    @patch('assistant.services.chat.retrieve_relevant_chunks')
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

    @patch(
        'assistant.services.chat.retrieve_relevant_chunks',
        side_effect=NoRelevantContextError('No matching study text.'),
    )
    def test_no_relevant_pdf_context_is_explained_without_a_fake_source(self, retrieve):
        response = self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'What is quantum entanglement?'},
            follow=True,
        )

        self.assertContains(response, 'find a relevant answer')
        retrieve.assert_called_once()
        assistant_message = self.conversation.messages.get(
            role=ChatMessage.Role.ASSISTANT,
        )
        self.assertEqual(assistant_message.sources, [])

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_new_conversation_auto_titles_and_owner_can_delete(
        self,
        retrieve,
        service_class,
    ):
        fresh = Conversation.objects.create(user=self.user, title='New conversation')
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=1,
            text='Django uses MTV architecture.',
            score=10,
        )]
        service_class.return_value.answer_question.return_value = 'Django follows MTV.'

        self.client.post(
            reverse('assistant:conversation_detail', args=[fresh.pk]),
            {'question': 'What architecture does Django use?'},
        )
        fresh.refresh_from_db()
        self.assertEqual(fresh.title, 'What architecture does Django use?')
        reopened = self.client.get(
            reverse('assistant:conversation_detail', args=[fresh.pk]),
        )
        self.assertContains(reopened, 'Django follows MTV.')
        history = self.client.get(reverse('assistant:conversation_list'))
        self.assertContains(history, fresh.title)

        other = get_user_model().objects.create_user(
            username='otherchat',
            password='Strong-Test-Password-2026',
        )
        self.client.force_login(other)
        private_detail = self.client.get(
            reverse('assistant:conversation_detail', args=[fresh.pk]),
        )
        self.assertEqual(private_detail.status_code, 404)
        forbidden = self.client.post(reverse('assistant:delete_conversation', args=[fresh.pk]))
        self.assertEqual(forbidden.status_code, 404)
        self.assertTrue(Conversation.objects.filter(pk=fresh.pk).exists())

        self.client.force_login(self.user)
        deleted = self.client.post(reverse('assistant:delete_conversation', args=[fresh.pk]))
        self.assertRedirects(deleted, reverse('assistant:conversation_list'))
        self.assertFalse(Conversation.objects.filter(pk=fresh.pk).exists())

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_follow_up_uses_recent_turns_for_context_and_retrieval(
        self,
        retrieve,
        service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Biology.pdf',
            page_number=4,
            text='Photosynthesis converts light energy.',
            score=1,
        )]
        service_class.return_value.answer_question.return_value = 'It converts light energy.'

        self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'Explain photosynthesis.'},
        )
        self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'Why does that happen?'},
        )

        self.assertIn('Explain photosynthesis.', retrieve.call_args_list[1].args[0])
        history = service_class.return_value.answer_question.call_args_list[1].kwargs['history']
        self.assertEqual(
            [message['role'] for message in history],
            ['student', 'assistant'],
        )
        self.assertEqual(history[0]['content'], 'Explain photosynthesis.')
        self.assertEqual(history[1]['content'], 'It converts light energy.')

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_more_than_twenty_questions_have_no_application_limit(
        self,
        retrieve,
        service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=1,
            text='The topic is covered in the study notes.',
            score=1,
        )]
        service_class.return_value.answer_question.return_value = 'Grounded answer.'

        for number in range(22):
            response = self.client.post(
                reverse('assistant:conversation_detail', args=[self.conversation.pk]),
                {'question': f'Explain topic number {number + 1}.'},
            )
            self.assertEqual(response.status_code, 302)

        self.assertEqual(
            self.conversation.messages.filter(role=ChatMessage.Role.STUDENT).count(),
            22,
        )
        self.assertEqual(
            self.conversation.messages.filter(role=ChatMessage.Role.ASSISTANT).count(),
            22,
        )
        self.assertEqual(service_class.return_value.answer_question.call_count, 22)
        final_history = service_class.return_value.answer_question.call_args.kwargs['history']
        self.assertEqual(len(final_history), 12)
        self.assertNotIn('Explain topic number 1.', str(final_history))

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_repeated_form_submission_does_not_duplicate_messages(
        self,
        retrieve,
        service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=1,
            text='Study material.',
            score=1,
        )]
        service_class.return_value.answer_question.return_value = 'Answer.'
        payload = {
            'question': 'Explain this section.',
            'submission_id': str(uuid.uuid4()),
        }
        url = reverse('assistant:conversation_detail', args=[self.conversation.pk])

        self.client.post(url, payload)
        self.client.post(url, payload)

        self.assertEqual(self.conversation.messages.count(), 2)
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(service_class.return_value.answer_question.call_count, 1)

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_long_markdown_answer_is_saved_and_rendered_without_truncation(
        self,
        retrieve,
        service_class,
    ):
        answer = '## Detailed explanation\n\n' + ('A careful explanation. ' * 600)
        answer += '\n\n- Final point: complete-tail-marker'
        retrieve.return_value = [SimpleNamespace(
            document_name='Notes.pdf',
            page_number=2,
            text='The source describes this topic.',
            score=1,
        )]
        service_class.return_value.answer_question.return_value = answer

        self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'Explain this topic.'},
        )
        response = self.client.get(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
        )

        self.assertContains(response, '<h3>Detailed explanation</h3>', html=True)
        self.assertContains(response, 'complete-tail-marker')
        self.assertEqual(
            self.conversation.messages.get(role=ChatMessage.Role.ASSISTANT).content,
            answer,
        )

    @patch('assistant.services.chat.GeminiService')
    @patch('assistant.services.chat.retrieve_relevant_chunks')
    def test_questions_about_different_topics_retrieve_topic_sources(
        self,
        retrieve,
        service_class,
    ):
        retrieve.side_effect = [
            [SimpleNamespace(
                document_name='Biology.pdf',
                page_number=3,
                text='Cells contain a nucleus.',
                score=1,
            )],
            [SimpleNamespace(
                document_name='Physics.pdf',
                page_number=8,
                text='Force equals mass times acceleration.',
                score=1,
            )],
        ]
        service_class.return_value.answer_question.side_effect = [
            'Cells contain a nucleus. [Biology.pdf, page 3]',
            'Force equals mass times acceleration. [Physics.pdf, page 8]',
        ]

        self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'What is a cell?'},
        )
        self.client.post(
            reverse('assistant:conversation_detail', args=[self.conversation.pk]),
            {'question': 'What is force?'},
        )

        messages = list(self.conversation.messages.filter(
            role=ChatMessage.Role.ASSISTANT,
        ))
        self.assertEqual(messages[0].sources, [{'document': 'Biology.pdf', 'page': 3}])
        self.assertEqual(messages[1].sources, [{'document': 'Physics.pdf', 'page': 8}])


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

        indexed_chunk = SimpleNamespace(
            document_id=owned_document.pk,
            document_name='Owned.pdf',
            page_number=3,
            chunk_index=0,
            text='Python functions can call other functions.',
            score=0,
            embedding=[1.0, 0.0],
        )
        with patch(
            'assistant.services.retrieval.index_document',
            return_value=[indexed_chunk],
        ) as index, patch(
            'assistant.services.retrieval.embed_texts',
            return_value=[[1.0, 0.0]],
        ):
            chunks = retrieve_relevant_chunks('Python functions', owner)

        self.assertEqual([chunk.document_id for chunk in chunks], [owned_document.pk])
        index.assert_called_once_with(owned_document)

    def test_retrieval_ranks_chunks_from_multiple_uploaded_pdfs(self):
        owner = get_user_model().objects.create_user(username='multi_pdf_owner')
        relevant_document = Document.objects.create(
            user=owner,
            title='Biology.pdf',
            file='pdfs/biology.pdf',
        )
        other_document = Document.objects.create(
            user=owner,
            title='Physics.pdf',
            file='pdfs/physics.pdf',
        )
        DocumentChunk.objects.create(
            document=relevant_document,
            page_number=4,
            chunk_index=0,
            text='Photosynthesis uses chlorophyll to absorb light.',
            embedding=[1.0, 0.0],
        )
        DocumentChunk.objects.create(
            document=other_document,
            page_number=8,
            chunk_index=0,
            text='Gravity attracts objects toward one another.',
            embedding=[0.0, 1.0],
        )

        with patch(
            'assistant.services.retrieval.embed_texts',
            return_value=[[1.0, 0.0]],
        ):
            chunks = retrieve_relevant_chunks(
                'How does photosynthesis use chlorophyll?',
                owner,
            )

        self.assertEqual(chunks[0].document_name, 'Biology.pdf')
        self.assertEqual(chunks[0].page_number, 4)
        self.assertEqual(
            {chunk.document_name for chunk in chunks},
            {'Biology.pdf', 'Physics.pdf'},
        )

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
                with patch(
                    'assistant.services.pdf_processing.embed_texts',
                    return_value=[[1.0, 0.0]],
                ):
                    indexed_chunks = index_document(document)
                stored_chunk = DocumentChunk.objects.get(document=document)
                with patch(
                    'assistant.services.retrieval.embed_texts',
                    return_value=[[1.0, 0.0]],
                ), patch('assistant.services.retrieval.index_document') as reindex:
                    retrieved_chunks = retrieve_relevant_chunks(
                        'PDF extraction test',
                        user,
                    )

        self.assertEqual(chunks[0].document_name, 'notes.pdf')
        self.assertEqual(chunks[0].page_number, 1)
        self.assertIn('PDF extraction test', chunks[0].text)
        self.assertEqual(indexed_chunks[0].embedding, [1.0, 0.0])
        self.assertEqual(stored_chunk.embedding, [1.0, 0.0])
        self.assertEqual(retrieved_chunks[0].document_name, 'notes.pdf')
        reindex.assert_not_called()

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
                with self.assertLogs(
                    'assistant.services.pdf_processing',
                    level='WARNING',
                ) as logs:
                    with self.assertRaisesRegex(DocumentProcessingError, 'OCR'):
                        extract_document_chunks(document)
        self.assertIn('no selectable text', '\n'.join(logs.output))


class EndToEndWorkflowTests(TestCase):
    @staticmethod
    def _build_pdf_bytes(text):
        writer = PdfWriter()
        page = writer.add_blank_page(width=400, height=400)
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
        content.set_data(f'BT /F1 12 Tf 10 200 Td ({text}) Tj ET'.encode('latin-1'))
        page[NameObject('/Contents')] = writer._add_object(content)
        buffer = BytesIO()
        writer.write(buffer)
        return buffer.getvalue()

    def test_full_student_workflow_from_register_to_logout(self):
        from quizzes.models import Quiz, QuizAttempt

        pdf_bytes = self._build_pdf_bytes(
            'Django is a Python web framework using MTV architecture.'
        )
        fake_quiz_json = (
            '{"title":"Django Basics","questions":[{"question":"Which architecture does Django follow?",'
            '"options":["MVC","MTV","MVVM","Flux"],"correct_answer":1,'
            '"explanation":"Django follows the MTV architecture."}]}'
        )
        fake_models = FakeModels(outcomes=[
            'Django is a Python web framework that uses MTV architecture. [invented.pdf, page 9]',
            fake_quiz_json,
        ])

        with TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                # 1. Register
                register_response = self.client.post(reverse('accounts:register'), {
                    'username': 'workflowstudent',
                    'email': 'workflow@example.com',
                    'password1': 'Strong-Test-Password-2026',
                    'password2': 'Strong-Test-Password-2026',
                })
                self.assertRedirects(register_response, reverse('accounts:login'))

                # 2. Login
                login_response = self.client.post(reverse('accounts:login'), {
                    'username': 'workflowstudent',
                    'password': 'Strong-Test-Password-2026',
                })
                self.assertRedirects(login_response, reverse('accounts:dashboard'))

                # 3. Dashboard
                dashboard_response = self.client.get(reverse('accounts:dashboard'))
                self.assertEqual(dashboard_response.status_code, 200)
                self.assertContains(dashboard_response, 'Welcome back, workflowstudent')

                # 4. Upload PDF
                vector = [1.0] + [0.0] * 767
                with patch(
                    'assistant.services.pdf_processing.embed_texts',
                    return_value=[vector],
                ):
                    upload_response = self.client.post(
                        reverse('materials:document_list'),
                        {'file': SimpleUploadedFile('django_notes.pdf', pdf_bytes, content_type='application/pdf')},
                    )
                self.assertRedirects(upload_response, reverse('materials:document_list'))
                document = Document.objects.get(user__username='workflowstudent')
                self.assertEqual(document.processing_status, 'ready')
                self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 1)

                # 5 & 6. Ask AI Question -> Get Answer with RAG sources
                conv_response = self.client.post(reverse('assistant:conversation_list'))
                conversation = Conversation.objects.get(user__username='workflowstudent')
                self.assertRedirects(
                    conv_response,
                    reverse('assistant:conversation_detail', args=[conversation.pk]),
                )

                with patch(
                    'assistant.services.pdf_processing.embed_texts',
                    return_value=[vector],
                ), patch(
                    'assistant.services.retrieval.embed_texts',
                    return_value=[vector],
                ), patch(
                    'assistant.services.chat.GeminiService',
                    return_value=GeminiService(
                        api_key='test-key',
                        model='test-model',
                        client=SimpleNamespace(models=fake_models),
                    ),
                ), patch(
                    'quizzes.views.GeminiService',
                    return_value=GeminiService(
                        api_key='test-key',
                        model='test-model',
                        client=SimpleNamespace(models=fake_models),
                    ),
                ):
                    chat_response = self.client.post(
                        reverse('assistant:conversation_detail', args=[conversation.pk]),
                        {'question': 'What architecture does Django use?'},
                    )
                    self.assertRedirects(
                        chat_response,
                        reverse('assistant:conversation_detail', args=[conversation.pk]),
                    )
                    conversation.refresh_from_db()
                    self.assertEqual(conversation.title, 'What architecture does Django use?')
                    assistant_message = conversation.messages.get(role=ChatMessage.Role.ASSISTANT)
                    self.assertIn('MTV architecture', assistant_message.content)
                    self.assertNotIn('[invented.pdf, page 9]', assistant_message.content)
                    self.assertEqual(
                        assistant_message.sources,
                        [{'document': 'django_notes.pdf', 'page': 1}],
                    )

                    # 7. Generate Quiz
                    quiz_response = self.client.post(reverse('quizzes:generate'), {
                        'document': document.pk,
                        'topic': 'Django architecture',
                        'difficulty': 'easy',
                        'question_count': 1,
                    })
                    quiz = Quiz.objects.get(user__username='workflowstudent')
                    self.assertRedirects(quiz_response, reverse('quizzes:take', args=[quiz.pk]))

                # 8. Submit Quiz
                question = quiz.questions.first()
                submit_response = self.client.post(
                    reverse('quizzes:take', args=[quiz.pk]),
                    {f'question_{question.pk}': '1'},
                )
                attempt = QuizAttempt.objects.get(user__username='workflowstudent', quiz=quiz)
                self.assertRedirects(
                    submit_response,
                    reverse('quizzes:attempt_result', args=[attempt.pk]),
                )

                # 9. View Score
                result_response = self.client.get(
                    reverse('quizzes:attempt_result', args=[attempt.pk])
                )
                self.assertEqual(result_response.status_code, 200)
                self.assertContains(result_response, '100.0%')
                self.assertContains(result_response, 'Correct')

                # 10. Check History & Profile
                history_response = self.client.get(reverse('quizzes:history'))
                self.assertEqual(history_response.status_code, 200)
                self.assertContains(history_response, 'Django Basics')

                profile_response = self.client.get(reverse('accounts:profile'))
                self.assertEqual(profile_response.status_code, 200)
                self.assertContains(profile_response, '100.0%')

                # 11. Logout
                logout_response = self.client.post(reverse('accounts:logout'))
                self.assertRedirects(logout_response, '/')
                self.assertNotIn('_auth_user_id', self.client.session)
