from django.urls import path

from . import views


app_name = 'quizzes'

urlpatterns = [
    path('', views.history, name='history'),
    path('generate/', views.generate, name='generate'),
    path('<int:pk>/take/', views.take, name='take'),
    path('attempts/<int:pk>/', views.attempt_result, name='attempt_result'),
]
