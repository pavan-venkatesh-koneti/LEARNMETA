from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from assistant.models import ChatMessage, Conversation
from materials.models import Document
from quizzes.models import QuizAttempt


class AuthenticationTests(TestCase):
    def test_registration_creates_user_and_redirects_to_login(self):
        response = self.client.post(reverse('accounts:register'), {
            'username': 'newstudent',
            'email': 'student@example.com',
            'password1': 'Strong-Test-Password-2026',
            'password2': 'Strong-Test-Password-2026',
        })

        self.assertRedirects(response, reverse('accounts:login'))
        user = get_user_model().objects.get(username='newstudent')
        self.assertEqual(user.email, 'student@example.com')
        self.assertTrue(user.check_password('Strong-Test-Password-2026'))

        login = self.client.post(reverse('accounts:login'), {
            'username': 'newstudent',
            'password': 'Strong-Test-Password-2026',
        })
        self.assertRedirects(login, '/accounts/dashboard/')

        dashboard = self.client.get('/accounts/dashboard/')
        self.assertEqual(dashboard.status_code, 200)

    def test_duplicate_email_is_rejected(self):
        get_user_model().objects.create_user(
            username='existing',
            email='student@example.com',
            password='Strong-Test-Password-2026',
        )

        response = self.client.post(reverse('accounts:register'), {
            'username': 'newstudent',
            'email': 'student@example.com',
            'password1': 'Strong-Test-Password-2026',
            'password2': 'Strong-Test-Password-2026',
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            get_user_model().objects.filter(username='newstudent').exists()
        )

    def test_duplicate_username_is_rejected_case_insensitively(self):
        get_user_model().objects.create_user(
            username='ExistingStudent',
            email='existing@example.com',
            password='Strong-Test-Password-2026',
        )

        response = self.client.post(reverse('accounts:register'), {
            'username': 'existingstudent',
            'email': 'new@example.com',
            'password1': 'Strong-Test-Password-2026',
            'password2': 'Strong-Test-Password-2026',
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            get_user_model().objects.filter(email='new@example.com').exists()
        )

    def test_login_and_logout(self):
        user = get_user_model().objects.create_user(
            username='newstudent',
            email='student@example.com',
            password='Strong-Test-Password-2026',
        )

        login = self.client.post(reverse('accounts:login'), {
            'username': 'newstudent',
            'password': 'Strong-Test-Password-2026',
        })
        self.assertRedirects(login, reverse('accounts:dashboard'))

        logout = self.client.post(reverse('accounts:logout'))
        self.assertRedirects(logout, '/')
        self.assertNotIn('_auth_user_id', self.client.session)

    def test_dashboard_requires_login(self):
        response = self.client.get(reverse('accounts:dashboard'))
        self.assertRedirects(
            response,
            f"{reverse('accounts:login')}?next={reverse('accounts:dashboard')}",
        )

    def test_dashboard_shows_only_logged_in_users_real_statistics(self):
        user = get_user_model().objects.create_user(
            username='dashboardstudent',
            password='Strong-Test-Password-2026',
        )
        other_user = get_user_model().objects.create_user(
            username='otherstudent',
            password='Strong-Test-Password-2026',
        )
        Document.objects.create(user=user, title='Algebra.pdf', file='pdfs/algebra.pdf')
        Document.objects.create(user=other_user, title='Private.pdf', file='pdfs/private.pdf')
        conversation = Conversation.objects.create(user=user, title='Algebra revision')
        ChatMessage.objects.create(
            conversation=conversation,
            role=ChatMessage.Role.STUDENT,
            content='What is a function?',
        )
        ChatMessage.objects.create(
            conversation=conversation,
            role=ChatMessage.Role.ASSISTANT,
            content='A saved answer.',
        )
        QuizAttempt.objects.create(
            user=user,
            title='Algebra quiz',
            score=3,
            total_questions=4,
        )
        QuizAttempt.objects.create(
            user=other_user,
            title='Other quiz',
            score=1,
            total_questions=2,
        )
        self.client.force_login(user)

        response = self.client.get(reverse('accounts:dashboard'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Welcome back, dashboardstudent')
        self.assertContains(response, 'Algebra.pdf')
        self.assertContains(response, 'Algebra revision')
        self.assertContains(response, 'Algebra quiz')
        self.assertContains(response, '75.0%')
        self.assertNotContains(response, 'Private.pdf')
        self.assertNotContains(response, 'Other quiz')

    def test_dashboard_navigation_pages_render_for_authenticated_user(self):
        self.client.force_login(
            get_user_model().objects.create_user(
                username='navigationstudent',
                password='Strong-Test-Password-2026',
            )
        )
        paths = (
            reverse('materials:document_list'),
            reverse('assistant:conversation_list'),
            reverse('quizzes:generate'),
            reverse('quizzes:history'),
            reverse('accounts:profile'),
        )

        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_invalid_login_shows_error(self):
        response = self.client.post(reverse('accounts:login'), {
            'username': 'missing',
            'password': 'incorrect',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Please enter a correct username and password')

    def test_profile_shows_real_account_statistics(self):
        user = get_user_model().objects.create_user(
            username='profilestudent',
            email='profile@example.com',
            password='Strong-Test-Password-2026',
        )
        Document.objects.create(user=user, title='Notes.pdf', file='pdfs/notes.pdf')
        Conversation.objects.create(user=user, title='Study thread')
        QuizAttempt.objects.create(
            user=user,
            title='Sample quiz',
            score=4,
            total_questions=5,
        )
        self.client.force_login(user)

        response = self.client.get(reverse('accounts:profile'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'profilestudent')
        self.assertContains(response, 'profile@example.com')
        self.assertContains(response, '80.0%')
