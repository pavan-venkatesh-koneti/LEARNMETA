from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render

from assistant.services.pdf_processing import DocumentProcessingError, extract_document_chunks
from assistant.services.gemini import GeminiService, GeminiServiceError
from assistant.services.retrieval import (
    NoRelevantContextError,
    format_context,
    retrieve_relevant_chunks,
)

from .forms import QuizGenerationForm
from .models import Quiz, QuizAttempt, QuizQuestion


@login_required
def history(request):
    attempts = QuizAttempt.objects.filter(user=request.user)
    return render(request, 'quizzes/history.html', {'attempts': attempts})


@login_required
def generate(request):
    form = QuizGenerationForm(request.POST or None, user=request.user)
    if request.method == 'POST' and form.is_valid():
        document = form.cleaned_data['document']
        topic = form.cleaned_data['topic'].strip()
        difficulty = form.cleaned_data['difficulty']
        question_count = form.cleaned_data['question_count']
        try:
            try:
                chunks = retrieve_relevant_chunks(
                    topic,
                    request.user,
                    documents=[document],
                    limit=8,
                )
            except NoRelevantContextError:
                # For single-PDF quiz generation, broad topics fall back to the document's chunks.
                chunks = extract_document_chunks(document)[:8]
            generated_quiz = GeminiService().generate_quiz(
                topic,
                difficulty,
                question_count,
                format_context(chunks),
            )
        except (DocumentProcessingError, GeminiServiceError) as exc:
            messages.error(request, str(exc))
        else:
            with transaction.atomic():
                quiz = Quiz.objects.create(
                    user=request.user,
                    document=document,
                    title=generated_quiz['title'][:200],
                    topic=topic,
                    difficulty=difficulty,
                    total_questions=question_count,
                )
                QuizQuestion.objects.bulk_create([
                    QuizQuestion(
                        quiz=quiz,
                        question_text=item['question'],
                        options=item['options'],
                        correct_answer=item['correct_answer'],
                        explanation=item['explanation'],
                    )
                    for item in generated_quiz['questions']
                ])
            return redirect('quizzes:take', pk=quiz.pk)
    return render(request, 'quizzes/generate.html', {
        'form': form,
        'has_documents': form.fields['document'].queryset.exists(),
    })


@login_required
def take(request, pk):
    quiz = get_object_or_404(
        Quiz.objects.prefetch_related('questions'),
        pk=pk,
        user=request.user,
    )
    questions = list(quiz.questions.all())
    if request.method == 'POST':
        answers = {}
        missing_answer = False
        for question in questions:
            answer = request.POST.get(f'question_{question.pk}')
            if answer not in {'0', '1', '2', '3'}:
                missing_answer = True
            else:
                answers[str(question.pk)] = int(answer)
        if missing_answer:
            messages.error(request, 'Select an answer for every question.')
            return render(request, 'quizzes/take.html', {
                'quiz': quiz,
                'questions': questions,
                'submitted_answers': answers,
            }, status=400)
        score = sum(
            answers[str(question.pk)] == question.correct_answer
            for question in questions
        )
        attempt = QuizAttempt.objects.create(
            user=request.user,
            quiz=quiz,
            title=quiz.title,
            score=score,
            total_questions=len(questions),
            answers=answers,
        )
        return redirect('quizzes:attempt_result', pk=attempt.pk)
    return render(request, 'quizzes/take.html', {
        'quiz': quiz,
        'questions': questions,
    })


@login_required
def attempt_result(request, pk):
    attempt = get_object_or_404(
        QuizAttempt.objects.select_related('quiz').prefetch_related('quiz__questions'),
        pk=pk,
        user=request.user,
    )
    results = []
    if attempt.quiz_id:
        for question in attempt.quiz.questions.all():
            selected = attempt.answers.get(str(question.pk))
            results.append({
                'question': question,
                'selected': selected,
                'is_correct': selected == question.correct_answer,
                'selected_text': (
                    question.options[selected]
                    if selected is not None and selected < len(question.options)
                    else None
                ),
                'correct_text': question.options[question.correct_answer],
            })
    return render(request, 'quizzes/result.html', {
        'attempt': attempt,
        'results': results,
    })
