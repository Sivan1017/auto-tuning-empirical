from __future__ import absolute_import
from django.conf.urls import patterns, include, url

from django.contrib import admin
from . import views.charts
admin.autodiscover()

urlpatterns = patterns('',


                       url(r'^admin/', include(admin.site.urls)),
                       url(r'^graph.png$', views.charts.display_graph, name='graph'),
                       url(r'^$', views.charts.display_full_page, name='graph_page'),
                       )
