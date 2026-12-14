from urllib.parse import urlsplit
from unittest.mock import AsyncMock

from asgiref.sync import async_to_sync
from django.contrib.auth.models import User
from django.core import mail
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from usuariosApp.models import Advertencia, ApelacionSuspension, AuditoriaAdmin, AvisoModeracion, RevisionAdvertencia
from usuariosApp.consumers import AdminReportesConsumer


class PrivacidadAvisosAdministrativosTests(SimpleTestCase):
    def test_las_apelaciones_por_websocket_exigen_superusuario(self):
        consumidor = AdminReportesConsumer()
        consumidor.user = User(pk=1)
        consumidor._es_admin_habilitado = AsyncMock(return_value=False)
        consumidor.send = AsyncMock()
        evento = {'categoria': 'APELACION', 'reporte_data': {'motivo': 'Información privada'}}
        async_to_sync(consumidor.nuevo_reporte)(evento)
        consumidor.send.assert_not_awaited()
        consumidor._es_admin_habilitado.assert_awaited_once_with(1, solo_superusuario=True)

        consumidor._es_admin_habilitado.return_value = True
        async_to_sync(consumidor.nuevo_reporte)(evento)
        consumidor.send.assert_awaited_once()


@override_settings(
    EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend',
    REXMARKET_URL_PUBLICA='https://rexmarket.example',
    CACHES={'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache', 'LOCATION': 'test-moderacion'}},
    CHANNEL_LAYERS={'default': {'BACKEND': 'channels.layers.InMemoryChannelLayer'}},
    PASSWORD_HASHERS=['django.contrib.auth.hashers.MD5PasswordHasher'],
)
class ModeracionCuentaTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.admin = User.objects.create_superuser('admin-prueba', 'admin@example.com', 'admin-test-password')
        cls.estudiante = User.objects.create_user('12345678-5', 'estudiante@example.com', 'password-del-estudiante')
        cls.otro = User.objects.create_user('otro-estudiante')

    def _emitir(self, motivo='Incumplimiento de las normas de convivencia.'):
        self.client.force_login(self.admin)
        ficha = self.client.get(reverse('ver_perfil_admin', args=[self.estudiante.pk]), secure=True)
        clave = ficha.context['clave_advertencia']
        ruta = reverse('sumar_advertencia_admin', args=[self.estudiante.pk])
        with self.captureOnCommitCallbacks(execute=True):
            respuesta = self.client.post(ruta, {'motivo': motivo, 'clave_emision': clave}, secure=True)
        self.assertEqual(respuesta.status_code, 302)
        return Advertencia.objects.filter(usuario=self.estudiante).first(), clave

    def _solicitar_revision(self, advertencia):
        self.client.force_login(self.estudiante)
        return self.client.post(
            reverse('solicitar_revision_advertencia', args=[advertencia.pk]),
            {'motivo': 'Solicito revisar los antecedentes de esta advertencia.'}, secure=True,
        )

    def test_advertencia_requiere_motivo_y_un_envio_repetido_no_suma(self):
        self.assertEqual(
            self.client.get(reverse('profile'), secure=True).status_code, 302,
        )
        advertencia, clave = self._emitir()
        ruta = reverse('sumar_advertencia_admin', args=[self.estudiante.pk])
        self.client.post(ruta, {'motivo': advertencia.motivo, 'clave_emision': clave}, secure=True)
        _, _ = self._emitir(motivo='')
        self.assertEqual(Advertencia.objects.filter(usuario=self.estudiante).count(), 1)
        self.estudiante.perfil.refresh_from_db()
        self.assertEqual(self.estudiante.perfil.advertencias, 1)
        self.assertEqual(AuditoriaAdmin.objects.filter(accion='ADVERTENCIA_MANUAL').count(), 1)
        self.client.force_login(self.estudiante)
        self.assertContains(self.client.get(reverse('profile'), secure=True), advertencia.motivo)
        avisos_url = reverse('avisos_moderacion')
        self.assertContains(self.client.get(avisos_url, secure=True), advertencia.motivo)
        self.client.post(avisos_url, secure=True)
        self.assertTrue(AvisoModeracion.objects.get(usuario=self.estudiante).leido)
        self.client.force_login(self.otro)
        self.assertNotContains(self.client.get(avisos_url, secure=True), advertencia.motivo)
        self.assertNotContains(self.client.get(reverse('profile'), secure=True), 'Advertencias activas')

    def test_revision_privada_con_csrf_y_retiro_auditado(self):
        advertencia, _ = self._emitir()
        solicitud = reverse('solicitar_revision_advertencia', args=[advertencia.pk])
        resolver = reverse('gestionar_advertencia_admin', args=[advertencia.pk])
        self.client.force_login(self.otro)
        self.assertEqual(self.client.post(solicitud, {'motivo': 'No soy el dueño de esta advertencia.'}, secure=True).status_code, 404)
        cliente_csrf = Client(enforce_csrf_checks=True)
        cliente_csrf.force_login(self.estudiante)
        self.assertEqual(cliente_csrf.post(solicitud, {'motivo': 'Quiero revisar esta advertencia.'}, secure=True).status_code, 403)
        self._solicitar_revision(advertencia)
        self._solicitar_revision(advertencia)
        revision = RevisionAdvertencia.objects.get(advertencia=advertencia)
        datos = {'accion': 'aprobar', 'revision_id': revision.pk, 'motivo': 'Los antecedentes permitieron corregir la advertencia.'}
        self.assertEqual(self.client.post(resolver, datos, secure=True).status_code, 403)
        self.client.force_login(self.admin)
        self.assertContains(self.client.get(reverse('gestion_usuarios'), secure=True), 'Revisar solicitud')
        self.client.post(resolver, datos, secure=True)
        self.client.post(resolver, datos, secure=True)
        revision.refresh_from_db()
        advertencia.refresh_from_db()
        self.estudiante.perfil.refresh_from_db()
        self.assertEqual(revision.estado, RevisionAdvertencia.Estado.APROBADA)
        self.assertIsNotNone(advertencia.fecha_retiro)
        self.assertEqual(self.estudiante.perfil.advertencias, 0)
        retiro = AuditoriaAdmin.objects.get(accion='ADVERTENCIA_RETIRADA')
        self.assertEqual(retiro.administrador, self.admin)
        self.assertIn('1 → 0', retiro.detalle)

    def test_rechazo_notifica_y_conserva_la_advertencia(self):
        advertencia, _ = self._emitir()
        self._solicitar_revision(advertencia)
        revision = advertencia.revisiones.get()
        self.client.force_login(self.admin)
        self.client.post(
            reverse('gestionar_advertencia_admin', args=[advertencia.pk]),
            {'accion': 'rechazar', 'revision_id': revision.pk, 'motivo': 'La revisión confirmó el incumplimiento.'},
            secure=True,
        )
        revision.refresh_from_db()
        advertencia.refresh_from_db()
        self.assertEqual(revision.estado, RevisionAdvertencia.Estado.RECHAZADA)
        self.assertIsNone(advertencia.fecha_retiro)
        self.assertTrue(AvisoModeracion.objects.filter(usuario=self.estudiante, detalle=revision.respuesta).exists())

    def test_suspension_por_tres_advertencias_envia_correo_y_apelacion_reactiva(self):
        for _ in range(3):
            self._emitir()
        self.estudiante.refresh_from_db()
        self.assertFalse(self.estudiante.is_active)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.estudiante.email])
        enlace = next(linea for linea in mail.outbox[0].body.splitlines() if linea.startswith('https://'))
        url = urlsplit(enlace)
        acceso = f'{url.path}?{url.query}'
        ruta = reverse('solicitar_apelacion')
        cliente = Client()
        cliente.post(ruta, {'motivo': 'Este descargo todavía no está autorizado.'}, secure=True)
        cliente.get(acceso + 'x', secure=True)
        self.assertNotContains(cliente.get(ruta, secure=True), self.estudiante.perfil.motivo_suspension)
        cliente.get(acceso, secure=True)
        self.assertContains(cliente.get(ruta, secure=True), 'Acumulaste 3 advertencias')
        cliente.post(ruta, {'motivo': 'Solicito la revisión de mi suspensión por el equipo.'}, secure=True)
        cliente.post(ruta, {'motivo': 'Intento duplicado del mismo formulario.'}, secure=True)
        apelacion = ApelacionSuspension.objects.get(usuario=self.estudiante)
        self.assertContains(cliente.get(ruta, secure=True), 'Pendiente de Revisión')
        self.client.force_login(self.admin)
        resolver = reverse('resolver_apelacion_admin', args=[apelacion.pk])
        with self.captureOnCommitCallbacks(execute=True):
            self.client.post(resolver, {'decision': 'aprobar', 'respuesta_admin': 'Se revisó y se aprueba la apelación.'}, secure=True)
            self.client.post(resolver, {'decision': 'aprobar', 'respuesta_admin': 'Reenvío de la misma resolución.'}, secure=True)
        self.estudiante.refresh_from_db()
        self.assertTrue(self.estudiante.is_active)
        self.assertEqual(self.estudiante.perfil.advertencias, 2)
        self.assertEqual(Advertencia.objects.filter(usuario=self.estudiante, fecha_retiro__isnull=True).count(), 2)
        self.assertEqual(len(mail.outbox), 2)
        self.assertIn('cuenta reactivada', mail.outbox[-1].subject.lower())
        self.assertNotContains(cliente.get(ruta, secure=True), 'Acumulaste 3 advertencias')

    def test_cambio_manual_envia_correo_por_transicion_y_login_consulta_estado(self):
        ruta = reverse('cambiar_estado_usuario', args=[self.estudiante.pk])
        self.client.force_login(self.admin)
        with self.captureOnCommitCallbacks(execute=True):
            for _ in range(2):
                self.client.post(ruta, {'accion': 'suspender', 'motivo': 'Suspensión administrativa de prueba.'}, secure=True)
        self.assertEqual(len(mail.outbox), 1)
        cliente = Client()
        respuesta = cliente.post(reverse('login'), {
            'username': self.estudiante.username, 'password': 'password-del-estudiante',
        }, secure=True)
        self.assertEqual(respuesta.url, reverse('solicitar_apelacion'))
        self.assertContains(cliente.get(respuesta.url, secure=True), 'Suspensión administrativa de prueba.')
        with self.captureOnCommitCallbacks(execute=True):
            for _ in range(2):
                self.client.post(ruta, {'accion': 'reactivar', 'motivo': 'Cuenta revisada y reactivada.'}, secure=True)
        self.assertEqual(len(mail.outbox), 2)
        self.estudiante.refresh_from_db()
        self.assertTrue(self.estudiante.is_active)

    def test_enlace_antiguo_no_abre_una_nueva_suspension(self):
        ruta = reverse('cambiar_estado_usuario', args=[self.estudiante.pk])
        self.client.force_login(self.admin)
        with self.captureOnCommitCallbacks(execute=True):
            self.client.post(ruta, {'accion': 'suspender', 'motivo': 'Primera suspensión de prueba.'}, secure=True)
        enlace = next(linea for linea in mail.outbox[0].body.splitlines() if linea.startswith('https://'))
        url = urlsplit(enlace)
        cliente = Client()
        cliente.get(f'{url.path}?{url.query}', secure=True)
        descargo_anterior = 'Este descargo corresponde a la primera suspensión.'
        cliente.post(url.path, {'motivo': descargo_anterior}, secure=True)
        with self.captureOnCommitCallbacks(execute=True):
            self.client.post(ruta, {'accion': 'reactivar', 'motivo': 'Se levantó la primera suspensión.'}, secure=True)
            self.client.post(ruta, {'accion': 'suspender', 'motivo': 'Segunda suspensión de prueba.'}, secure=True)
        cliente.get(f'{url.path}?{url.query}', secure=True)
        self.assertNotContains(cliente.get(url.path, secure=True), 'Segunda suspensión de prueba.')
        enlace_nuevo = next(linea for linea in mail.outbox[-1].body.splitlines() if linea.startswith('https://'))
        url_nueva = urlsplit(enlace_nuevo)
        cliente.get(f'{url_nueva.path}?{url_nueva.query}', secure=True)
        pantalla_nueva = cliente.get(url_nueva.path, secure=True)
        self.assertContains(pantalla_nueva, 'Segunda suspensión de prueba.')
        self.assertNotContains(pantalla_nueva, descargo_anterior)

    def test_retirar_advertencia_no_reactiva_una_cuenta_suspendida(self):
        advertencia, _ = self._emitir()
        self._solicitar_revision(advertencia)
        self.client.force_login(self.admin)
        self.client.post(
            reverse('cambiar_estado_usuario', args=[self.estudiante.pk]),
            {'accion': 'suspender', 'motivo': 'Suspensión por una decisión aparte.'}, secure=True,
        )
        self.client.post(
            reverse('gestionar_advertencia_admin', args=[advertencia.pk]),
            {'accion': 'retirar', 'motivo': 'Se corrigió esta advertencia en particular.'}, secure=True,
        )
        self.estudiante.refresh_from_db()
        self.assertFalse(self.estudiante.is_active)
        self.assertTrue(self.estudiante.perfil.esta_baneado)
        self.assertEqual(self.estudiante.perfil.advertencias, 0)
        self.assertEqual(advertencia.revisiones.get().estado, RevisionAdvertencia.Estado.APROBADA)
