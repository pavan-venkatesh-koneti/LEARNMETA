from pathlib import Path

from django import forms

from .models import Document


class DocumentUploadForm(forms.ModelForm):
    max_file_size = 20 * 1024 * 1024

    class Meta:
        model = Document
        fields = ('file',)

    def clean_file(self):
        uploaded_file = self.cleaned_data['file']
        if Path(uploaded_file.name).suffix.lower() != '.pdf':
            raise forms.ValidationError('Only PDF files can be uploaded.')
        if uploaded_file.size > self.max_file_size:
            raise forms.ValidationError('The PDF must be 20 MB or smaller.')
        if uploaded_file.read(5) != b'%PDF-':
            raise forms.ValidationError('This file does not appear to be a valid PDF.')
        uploaded_file.seek(0)
        return uploaded_file
