from django.urls import path
from . import views

urlpatterns = [
    path('', views.index_view, name='index'),
    path('pneumonia/', views.pneumonia_view, name='pneumonia_view'),
    path('ann/', views.ann_view, name='ann_view'),
    path('cnn/', views.cnn_view, name='cnn_view'),
    path('lstm/', views.lstm_view, name='lstm_view'),
    path('rnn/', views.rnn_view, name='rnn_view'),
]
