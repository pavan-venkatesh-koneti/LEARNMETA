from django.db import models
from django.conf import settings


class Document(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='documents',
    )
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to='pdfs/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processing_status = models.CharField(max_length=20, default='uploaded')

    class Meta:
        ordering = ('-uploaded_at',)

    def __str__(self):
        return self.title


class DocumentChunk(models.Model):
    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name='chunks',
    )
    page_number = models.PositiveIntegerField()
    chunk_index = models.PositiveIntegerField()
    text = models.TextField()
    embedding = models.JSONField(default=list)

    class Meta:
        ordering = ('page_number', 'chunk_index')
        constraints = [
            models.UniqueConstraint(
                fields=('document', 'page_number', 'chunk_index'),
                name='unique_document_chunk_location',
            ),
        ]

    def __str__(self):
        return f'{self.document.title}, page {self.page_number}, chunk {self.chunk_index}'
