from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db.models import Avg, ExpressionWrapper, F, FloatField
from django.shortcuts import redirect, render

from assistant.models import ChatMessage, Conversation
from materials.models import Document
from quizzes.models import QuizAttempt

from .forms import RegistrationForm


def register(request):
    if request.user.is_authenticated:
        return redirect('accounts:dashboard')

    if request.method == 'POST':
        form = RegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'Your account has been created. Please log in.')
            return redirect('accounts:login')
    else:
        form = RegistrationForm()

    return render(request, 'accounts/register.html', {'form': form})


@login_required
def dashboard(request):
    user = request.user
    attempts = QuizAttempt.objects.filter(user=user)
    average_score = attempts.aggregate(
        average=Avg(
            ExpressionWrapper(
                F('score') * 100.0 / F('total_questions'),
                output_field=FloatField(),
            )
        )
    )['average']
    context = {
        'document_count': Document.objects.filter(user=user).count(),
        'question_count': ChatMessage.objects.filter(
            conversation__user=user,
            role=ChatMessage.Role.STUDENT,
        ).count(),
        'quiz_count': attempts.count(),
        'average_score': average_score,
        'recent_documents': Document.objects.filter(user=user)[:5],
        'recent_conversations': Conversation.objects.filter(user=user)[:5],
        'recent_attempts': attempts[:5],
    }
    return render(request, 'dashboard/dashboard.html', context)


@login_required
def profile(request):
    user = request.user
    attempts = QuizAttempt.objects.filter(user=user)
    average_score = attempts.aggregate(
        average=Avg(
            ExpressionWrapper(
                F('score') * 100.0 / F('total_questions'),
                output_field=FloatField(),
            )
        )
    )['average']
    return render(request, 'accounts/profile.html', {
        'document_count': Document.objects.filter(user=user).count(),
        'conversation_count': Conversation.objects.filter(user=user).count(),
        'quiz_count': attempts.count(),
        'average_score': average_score,
    })
