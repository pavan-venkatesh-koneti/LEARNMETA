from django.urls import path

from . import views


app_name = 'assistant'

urlpatterns = [
    path('', views.conversation_list, name='conversation_list'),
    path('<int:pk>/', views.conversation_detail, name='conversation_detail'),
    path('<int:pk>/delete/', views.delete_conversation, name='delete_conversation'),
]
