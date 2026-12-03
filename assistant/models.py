from django.db import models
from django.db.models import Q
from django.conf import settings


class Conversation(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='conversations',
    )
    title = models.CharField(max_length=200, default='New conversation')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ('-updated_at',)

    def __str__(self):
        return self.title


class ChatMessage(models.Model):
    class Role(models.TextChoices):
        STUDENT = 'student', 'Student'
        ASSISTANT = 'assistant', 'Assistant'

    conversation = models.ForeignKey(
        Conversation,
        on_delete=models.CASCADE,
        related_name='messages',
    )
    role = models.CharField(max_length=10, choices=Role.choices)
    content = models.TextField()
    sources = models.JSONField(default=list, blank=True)
    submission_id = models.UUIDField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('created_at', 'pk')
        indexes = [
            models.Index(
                fields=('conversation', 'created_at', 'id'),
                name='chat_msg_history_idx',
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=('conversation', 'submission_id', 'role'),
                condition=Q(submission_id__isnull=False),
                name='unique_chat_submission_role',
            ),
        ]

    def __str__(self):
        return f'{self.get_role_display()} message in {self.conversation}'
