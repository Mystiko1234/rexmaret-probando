import math

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from usuariosApp.models import Conversation, Pedido, Producto, Sede


@override_settings(CACHES={
    'default': {
        'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
        'LOCATION': 'pruebas-geocerca-presencial',
    },
})
class GeocercaEntregaPresencialTests(TestCase):
    latitud_pin = -35.45
    longitud_pin = -73.25
    token_qr = 'a' * 64

    @classmethod
    def setUpTestData(cls):
        sede = Sede.objects.create(
            nombre='Sede de pruebas', region='VII', comuna='Talca',
            latitud=cls.latitud_pin - 0.001, longitud=cls.longitud_pin,
            radio_permitido_metros=150,
        )
        cls.comprador = User.objects.create(username='comprador-prueba')
        cls.vendedor = User.objects.create(username='vendedor-prueba')
        cls.producto = Producto.objects.create(
            nombre='Producto de prueba', precio='10000', vendedor=cls.vendedor, sede=sede,
            reservado=True, comision_pagada=True,
        )
        cls.conversacion = Conversation.objects.create(producto=cls.producto)
        cls.conversacion.participants.add(cls.comprador, cls.vendedor)
        cls.pedido = Pedido.objects.create(
            conversacion=cls.conversacion, comprador=cls.comprador, vendedor=cls.vendedor,
            estado='en_camino', tipo_entrega='presencial', lugar_nombre='Pin de prueba',
            latitud=str(cls.latitud_pin), longitud=str(cls.longitud_pin), token_qr=cls.token_qr,
            salida_comprador=timezone.now(), salida_vendedor=timezone.now(),
        )

    def _ubicacion(self, distancia_metros):
        return {
            'latitud': self.latitud_pin + math.degrees(distancia_metros / 6_371_000),
            'longitud': self.longitud_pin,
        }

    def _marcar_llegada(self, usuario, distancia_metros):
        self.client.force_login(usuario)
        return self.client.post(
            reverse('tracking_actualizar_estado', args=[self.conversacion.id]),
            {'estado': 'en_sitio', 'pedido_id': self.pedido.id, **self._ubicacion(distancia_metros)},
            content_type='application/json',
            secure=True,
        )

    def _validar_qr(self, ubicacion):
        self.client.force_login(self.vendedor)
        return self.client.post(
            reverse('tracking_validar_qr', args=[self.conversacion.id]),
            {'qr_token': self.token_qr, **ubicacion},
            content_type='application/json',
            secure=True,
        )

    def test_llegada_usa_el_pin_y_no_el_radio_de_la_sede(self):
        respuesta = self._marcar_llegada(self.comprador, 10.1)
        self.assertEqual(respuesta.status_code, 400)
        self.assertIn('10 metros', respuesta.json()['error'])
        self.pedido.refresh_from_db()
        self.assertFalse(self.pedido.comprador_en_sitio)
        self.assertIsNone(self.pedido.fecha_llegada_sitio)

        respuesta = self._marcar_llegada(self.comprador, 9.9)
        self.assertEqual(respuesta.status_code, 200)
        self.pedido.refresh_from_db()
        self.assertTrue(self.pedido.comprador_en_sitio)
        self.assertEqual(self.pedido.quien_llego_primero, self.comprador)

    def test_qr_exige_ambas_llegadas_y_escaneo_dentro_del_radio(self):
        self.assertEqual(self._marcar_llegada(self.comprador, 9).status_code, 200)
        self.assertEqual(self._validar_qr(self._ubicacion(9)).status_code, 400)
        self.assertEqual(self._marcar_llegada(self.vendedor, 9).status_code, 200)

        respuesta = self._validar_qr(self._ubicacion(10.1))
        self.assertEqual(respuesta.status_code, 400)
        self.assertIn('10 metros', respuesta.json()['error'])
        self.pedido.refresh_from_db()
        self.assertEqual(self.pedido.token_qr, self.token_qr)

        respuesta = self._validar_qr(self._ubicacion(9.9))
        self.assertEqual(respuesta.status_code, 200)
        self.assertTrue(respuesta.json()['valido'])
        self.pedido.refresh_from_db()
        self.producto.refresh_from_db()
        self.assertEqual(self.pedido.estado, 'completado')
        self.assertIsNone(self.pedido.token_qr)
        self.assertTrue(self.producto.vendido)
        self.assertEqual(self._validar_qr(self._ubicacion(9.9)).status_code, 409)

    def test_qr_rechaza_si_falta_el_gps_o_el_pin(self):
        Pedido.objects.filter(pk=self.pedido.pk).update(
            estado='en_sitio', comprador_en_sitio=True, vendedor_en_sitio=True,
        )
        respuesta = self._validar_qr({})
        self.assertEqual(respuesta.status_code, 400)
        self.assertIn('ubicación GPS', respuesta.json()['error'])

        Pedido.objects.filter(pk=self.pedido.pk).update(latitud=None)
        respuesta = self._validar_qr(self._ubicacion(0))
        self.assertEqual(respuesta.status_code, 400)
        self.assertIn('coordenadas GPS válidas', respuesta.json()['error'])
