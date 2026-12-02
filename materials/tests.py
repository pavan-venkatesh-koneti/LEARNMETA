from django.test import TestCase
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from django.urls import reverse
from tempfile import TemporaryDirectory

from .models import Document


class DocumentTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='documentowner',
            password='Strong-Test-Password-2026',
        )
        self.other_user = get_user_model().objects.create_user(
            username='notowner',
            password='Strong-Test-Password-2026',
        )

    def test_valid_pdf_upload_and_owner_only_delete(self):
        with TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                self.client.force_login(self.user)
                response = self.client.post(
                    reverse('materials:document_list'),
                    {'file': SimpleUploadedFile(
                        'study-notes.pdf',
                        b'%PDF-1.4 test document',
                        content_type='application/pdf',
                    )},
                )
                self.assertRedirects(response, reverse('materials:document_list'))
                document = Document.objects.get(user=self.user)
                self.assertEqual(document.title, 'study-notes.pdf')

                response = self.client.get(
                    reverse('materials:download_document', args=[document.pk])
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response['Content-Type'], 'application/pdf')
                self.assertIn(b'%PDF-', b''.join(response.streaming_content))

                self.client.force_login(self.other_user)
                response = self.client.get(
                    reverse('materials:download_document', args=[document.pk])
                )
                self.assertEqual(response.status_code, 404)
                response = self.client.post(
                    reverse('materials:delete_document', args=[document.pk])
                )
                self.assertEqual(response.status_code, 404)
                self.assertTrue(Document.objects.filter(pk=document.pk).exists())

                self.client.force_login(self.user)
                response = self.client.post(
                    reverse('materials:delete_document', args=[document.pk])
                )
                self.assertRedirects(response, reverse('materials:document_list'))
                self.assertFalse(Document.objects.filter(pk=document.pk).exists())

    def test_rejects_non_pdf_upload(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse('materials:document_list'),
            {'file': SimpleUploadedFile(
                'notes.txt',
                b'not a PDF',
                content_type='text/plain',
            )},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Only PDF files can be uploaded.')
        self.assertFalse(Document.objects.filter(user=self.user).exists())
