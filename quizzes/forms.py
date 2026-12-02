from django import forms

from materials.models import Document


class QuizGenerationForm(forms.Form):
    document = forms.ModelChoiceField(
        queryset=Document.objects.none(),
        empty_label='Choose a PDF',
    )
    topic = forms.CharField(max_length=200)
    difficulty = forms.ChoiceField(choices=(
        ('easy', 'Easy'),
        ('medium', 'Medium'),
        ('hard', 'Hard'),
    ))
    question_count = forms.IntegerField(min_value=1, max_value=10, initial=5)

    def __init__(self, *args, user, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['document'].queryset = Document.objects.filter(user=user)
