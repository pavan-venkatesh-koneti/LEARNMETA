from django.test import TestCase
from django.contrib.auth import get_user_model
from django.urls import reverse
from types import SimpleNamespace
from unittest.mock import patch

from materials.models import Document

from .forms import QuizGenerationForm
from .models import Quiz, QuizAttempt, QuizQuestion


class QuizIntegrationTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='quizstudent',
            password='Strong-Test-Password-2026',
        )
        self.other_user = get_user_model().objects.create_user(
            username='otherstudent',
            password='Strong-Test-Password-2026',
        )
        self.document = Document.objects.create(
            user=self.user,
            title='Biology.pdf',
            file='pdfs/biology.pdf',
        )
        self.client.force_login(self.user)

    def test_generation_form_accepts_large_question_counts_without_a_fixed_maximum(self):
        for question_count in (10, 20, 50, 100, 125):
            with self.subTest(question_count=question_count):
                form = QuizGenerationForm({
                    'document': self.document.pk,
                    'topic': 'Cells',
                    'difficulty': 'easy',
                    'question_count': question_count,
                }, user=self.user)

                self.assertTrue(form.is_valid(), form.errors.as_text())
        self.assertIsNone(QuizGenerationForm(
            user=self.user,
        ).fields['question_count'].max_value)

    @patch('quizzes.views.GeminiService')
    @patch('quizzes.views.retrieve_relevant_chunks')
    def test_generate_save_take_and_grade_quiz(self, retrieve, service_class):
        retrieve.return_value = [SimpleNamespace(
            document_name='Biology.pdf',
            page_number=1,
            text='Cells are the basic units of life.',
            score=2,
        )]
        service_class.return_value.generate_quiz.return_value = {
            'title': 'Cell Biology',
            'questions': [
                {
                    'question': 'What is the basic unit of life?',
                    'options': ['Cell', 'Atom', 'Organ', 'Tissue'],
                    'correct_answer': 0,
                    'explanation': 'Cells are the basic units of life.',
                },
                {
                    'question': 'Which is smaller?',
                    'options': ['Organ', 'Cell', 'Organism', 'System'],
                    'correct_answer': 1,
                    'explanation': 'A cell is smaller than an organ.',
                },
            ],
        }

        generated = self.client.post(reverse('quizzes:generate'), {
            'document': self.document.pk,
            'topic': 'Cells',
            'difficulty': 'easy',
            'question_count': 2,
        })

        quiz = Quiz.objects.get(user=self.user)
        self.assertRedirects(generated, reverse('quizzes:take', args=[quiz.pk]))
        self.assertEqual(quiz.questions.count(), 2)
        self.assertEqual(retrieve.call_args.kwargs['documents'], [self.document])

        result = self.client.post(reverse('quizzes:take', args=[quiz.pk]), {
            f'question_{quiz.questions.all()[0].pk}': '0',
            f'question_{quiz.questions.all()[1].pk}': '3',
        })
        attempt = QuizAttempt.objects.get(user=self.user, quiz=quiz)
        self.assertEqual(attempt.score, 1)
        self.assertEqual(attempt.total_questions, 2)
        self.assertEqual(attempt.percentage, 50)
        self.assertRedirects(
            result,
            reverse('quizzes:attempt_result', args=[attempt.pk]),
        )
        self.assertEqual(result.status_code, 302)
        self.assertEqual(self.client.get(result.url).status_code, 200)

    def test_users_cannot_open_another_users_quiz(self):
        quiz = Quiz.objects.create(
            user=self.user,
            document=self.document,
            title='Cell Biology',
            topic='Cells',
            difficulty=Quiz.Difficulty.EASY,
            total_questions=1,
        )
        QuizQuestion.objects.create(
            quiz=quiz,
            question_text='Question?',
            options=['A', 'B', 'C', 'D'],
            correct_answer=0,
            explanation='Reason.',
        )
        self.client.force_login(self.other_user)

        response = self.client.get(reverse('quizzes:take', args=[quiz.pk]))

        self.assertEqual(response.status_code, 404)

    def test_generation_form_only_offers_users_own_pdfs(self):
        Document.objects.create(
            user=self.other_user,
            title='Private.pdf',
            file='pdfs/private.pdf',
        )

        response = self.client.get(reverse('quizzes:generate'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Biology.pdf')
        self.assertNotContains(response, 'Private.pdf')

    def test_incomplete_quiz_submission_preserves_selected_answers(self):
        quiz = Quiz.objects.create(
            user=self.user,
            document=self.document,
            title='Cell Biology',
            topic='Cells',
            difficulty=Quiz.Difficulty.EASY,
            total_questions=2,
        )
        q1 = QuizQuestion.objects.create(
            quiz=quiz,
            question_text='Question 1?',
            options=['A1', 'B1', 'C1', 'D1'],
            correct_answer=0,
            explanation='Reason 1.',
        )
        QuizQuestion.objects.create(
            quiz=quiz,
            question_text='Question 2?',
            options=['A2', 'B2', 'C2', 'D2'],
            correct_answer=1,
            explanation='Reason 2.',
        )

        response = self.client.post(
            reverse('quizzes:take', args=[quiz.pk]),
            {f'question_{q1.pk}': '0'},
        )

        self.assertEqual(response.status_code, 400)
        self.assertContains(response, 'Select an answer for every question.', status_code=400)
        self.assertEqual(response.context['submitted_answers'], {str(q1.pk): 0})

    @patch('quizzes.views.GeminiService')
    @patch('quizzes.views.retrieve_relevant_chunks')
    def test_100_question_quiz_renders_scores_and_reviews_every_question(
        self,
        retrieve,
        service_class,
    ):
        retrieve.return_value = [SimpleNamespace(
            document_name='Biology.pdf',
            page_number=1,
            text='The source describes 100 separate concepts.',
            score=1,
        )]
        generated_questions = [
            {
                'question': f'Generated question {number}?',
                'options': [
                    f'Correct answer {number}',
                    f'Wrong answer A {number}',
                    f'Wrong answer B {number}',
                    f'Wrong answer C {number}',
                ],
                'correct_answer': 0,
                'explanation': f'The source supports concept {number}.',
            }
            for number in range(1, 101)
        ]
        service_class.return_value.generate_quiz.return_value = {
            'title': '100 concepts',
            'questions': generated_questions,
        }

        generated = self.client.post(reverse('quizzes:generate'), {
            'document': self.document.pk,
            'topic': 'Cells',
            'difficulty': 'easy',
            'question_count': 100,
        })

        quiz = Quiz.objects.get(user=self.user)
        self.assertRedirects(generated, reverse('quizzes:take', args=[quiz.pk]))
        self.assertEqual(quiz.total_questions, 100)
        self.assertEqual(quiz.questions.count(), 100)

        take_response = self.client.get(reverse('quizzes:take', args=[quiz.pk]))
        self.assertContains(take_response, '0 of 100 answered')
        self.assertContains(take_response, '100. Generated question 100?')

        answers = {
            f'question_{question.pk}': '0'
            for question in quiz.questions.all()
        }
        submission = self.client.post(
            reverse('quizzes:take', args=[quiz.pk]),
            answers,
        )
        attempt = QuizAttempt.objects.get(user=self.user, quiz=quiz)
        self.assertRedirects(
            submission,
            reverse('quizzes:attempt_result', args=[attempt.pk]),
        )
        self.assertEqual(attempt.score, 100)
        self.assertEqual(attempt.total_questions, 100)

        result_response = self.client.get(
            reverse('quizzes:attempt_result', args=[attempt.pk]),
        )
        self.assertEqual(len(result_response.context['results']), 100)
        self.assertContains(result_response, 'Score: 100 / 100')
        self.assertContains(result_response, 'Generated question 100?')
