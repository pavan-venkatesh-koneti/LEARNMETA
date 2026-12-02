from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.core.mail import send_mail
from django.shortcuts import get_object_or_404, redirect, render

from .forms import ContactForm, QuestionForm
from .models import ChatMessage, Conversation
from .rag import DocumentProcessingError, format_context, retrieve_relevant_chunks
from .services.gemini import GeminiService, GeminiServiceError


def home(request):
    if request.method == 'POST':
        form = ContactForm(request.POST)
        if form.is_valid():
            send_mail(
                subject=f"LearnMate contact: {form.cleaned_data['subject']}",
                message=(
                    f"From: {form.cleaned_data['name']} "
                    f"<{form.cleaned_data['email']}>\n\n"
                    f"{form.cleaned_data['message']}"
                ),
                from_email=settings.DEFAULT_FROM_EMAIL,
                recipient_list=[settings.DEFAULT_FROM_EMAIL],
                fail_silently=False,
            )
            messages.success(request, 'Your message has been received.')
            return redirect('home')
    else:
        form = ContactForm()
    return render(request, 'home.html', {'contact_form': form})


@login_required
def conversation_list(request):
    if request.method == 'POST':
        conversation = Conversation.objects.create(
            user=request.user,
            title='New conversation',
        )
        return redirect('assistant:conversation_detail', pk=conversation.pk)
    conversations = Conversation.objects.filter(user=request.user)
    return render(request, 'assistant/conversation_list.html', {
        'conversations': conversations,
    })


@login_required
def conversation_detail(request, pk):
    conversation = get_object_or_404(Conversation, pk=pk, user=request.user)
    form = QuestionForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        question = form.cleaned_data['question'].strip()
        if not question:
            form.add_error('question', 'Enter a question.')
        else:
            ChatMessage.objects.create(
                conversation=conversation,
                role=ChatMessage.Role.STUDENT,
                content=question,
            )
            try:
                chunks = retrieve_relevant_chunks(question, request.user)
                answer = GeminiService().answer_question(
                    question,
                    format_context(chunks),
                )
            except (DocumentProcessingError, GeminiServiceError) as exc:
                messages.error(request, str(exc))
            else:
                sources = [
                    {'document': chunk.document_name, 'page': chunk.page_number}
                    for chunk in chunks
                ]
                unique_sources = list({
                    (source['document'], source['page']): source
                    for source in sources
                }.values())
                ChatMessage.objects.create(
                    conversation=conversation,
                    role=ChatMessage.Role.ASSISTANT,
                    content=answer,
                    sources=unique_sources,
                )
            conversation.save(update_fields=['updated_at'])
            return redirect('assistant:conversation_detail', pk=conversation.pk)

    return render(request, 'assistant/conversation_detail.html', {
        'conversation': conversation,
        'chat_messages': conversation.messages.all(),
        'form': form,
    })