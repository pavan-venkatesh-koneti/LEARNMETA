import uuid

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.core.mail import send_mail
from django.shortcuts import get_object_or_404, redirect, render

from .forms import ContactForm, QuestionForm
from .models import ChatMessage, Conversation
from .services.chat import ChatService
from .services.gemini import GeminiServiceError
from .services.pdf_processing import DocumentProcessingError
from .services.retrieval import NoRelevantContextError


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
            submission_id = form.cleaned_data['submission_id'] or uuid.uuid4()
            student_message, created = ChatMessage.objects.get_or_create(
                conversation=conversation,
                role=ChatMessage.Role.STUDENT,
                submission_id=submission_id,
                defaults={'content': question},
            )
            if student_message.content != question:
                form.add_error(
                    'question',
                    'This form was already used for a different question. Refresh and try again.',
                )
                return render(request, 'assistant/conversation_detail.html', {
                    'conversation': conversation,
                    'chat_messages': conversation.messages.all(),
                    'form': form,
                })
            if not created and conversation.messages.filter(
                role=ChatMessage.Role.ASSISTANT,
                submission_id=submission_id,
            ).exists():
                return redirect('assistant:conversation_detail', pk=conversation.pk)

            answer = None
            sources = []
            try:
                response = ChatService().answer_question(
                    conversation,
                    request.user,
                    question,
                    exclude_message_id=student_message.pk,
                )
            except NoRelevantContextError:
                answer = (
                    "I couldn't find a relevant answer in your uploaded PDFs. "
                    'Try asking about a topic covered in your materials.'
                )
                sources = []
            except (DocumentProcessingError, GeminiServiceError) as exc:
                messages.error(request, str(exc))
            else:
                sources = [
                    {'document': chunk.document_name, 'page': chunk.page_number}
                    for chunk in response.chunks
                ]
                unique_sources = list({
                    (source['document'], source['page']): source
                    for source in sources
                }.values())
                sources = unique_sources
                answer = response.content

            if answer is not None:
                ChatMessage.objects.get_or_create(
                    conversation=conversation,
                    role=ChatMessage.Role.ASSISTANT,
                    submission_id=submission_id,
                    defaults={'content': answer, 'sources': sources},
                )
            if conversation.title == 'New conversation':
                conversation.title = (
                    question[:77].rstrip() + '...' if len(question) > 80 else question
                )
                conversation.save(update_fields=['title', 'updated_at'])
            else:
                conversation.save(update_fields=['updated_at'])
            return redirect('assistant:conversation_detail', pk=conversation.pk)

    return render(request, 'assistant/conversation_detail.html', {
        'conversation': conversation,
        'chat_messages': conversation.messages.all(),
        'form': form,
    })


@login_required
def delete_conversation(request, pk):
    if request.method == 'POST':
        conversation = get_object_or_404(Conversation, pk=pk, user=request.user)
        conversation.delete()
        messages.success(request, 'Conversation deleted.')
    return redirect('assistant:conversation_list')