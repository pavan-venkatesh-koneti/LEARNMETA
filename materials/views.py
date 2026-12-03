from pathlib import Path

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse
from django.shortcuts import get_object_or_404, redirect, render

from assistant.services.pdf_processing import DocumentProcessingError, index_document

from .forms import DocumentUploadForm
from .models import Document


@login_required
def document_list(request):
    if request.method == 'POST':
        form = DocumentUploadForm(request.POST, request.FILES)
        if form.is_valid():
            document = form.save(commit=False)
            document.user = request.user
            document.title = Path(document.file.name).name
            document.save()
            try:
                chunks = index_document(document)
            except DocumentProcessingError as exc:
                document.processing_status = 'needs_attention'
                document.save(update_fields=['processing_status'])
                messages.warning(request, f'Uploaded "{document.title}", but text extraction reported: {exc}')
            else:
                document.processing_status = 'ready'
                document.save(update_fields=['processing_status'])
                messages.success(
                    request,
                    f'"{document.title}" uploaded and indexed ({len(chunks)} text chunks ready).',
                )
            return redirect('materials:document_list')
    else:
        form = DocumentUploadForm()
    documents = Document.objects.filter(user=request.user)
    return render(request, 'materials/document_list.html', {
        'form': form,
        'documents': documents,
    })


@login_required
def delete_document(request, pk):
    if request.method == 'POST':
        document = get_object_or_404(Document, pk=pk, user=request.user)
        title = document.title
        document.file.delete(save=False)
        document.delete()
        messages.success(request, f'Deleted "{title}".')
    return redirect('materials:document_list')


@login_required
def download_document(request, pk):
    document = get_object_or_404(Document, pk=pk, user=request.user)
    return FileResponse(
        document.file.open('rb'),
        content_type='application/pdf',
        as_attachment=False,
        filename=document.title,
    )
