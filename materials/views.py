from pathlib import Path

from django.contrib.auth.decorators import login_required
from django.http import FileResponse
from django.shortcuts import get_object_or_404, redirect, render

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
        document.file.delete(save=False)
        document.delete()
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
