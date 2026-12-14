import logging
from urllib.parse import urlencode

from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer
from django.conf import settings
from django.core import signing
from django.core.mail import send_mail
from django.db import transaction
from django.urls import reverse


logger = logging.getLogger(__name__)
SAL_VERIFICACION_APELACION = 'rexmarket.apelacion-suspension'


def firmar_acceso_apelacion(perfil):
    return signing.dumps(
        {'usuario': perfil.usuario_id, 'suspension': str(perfil.marca_suspension)},
        salt=SAL_VERIFICACION_APELACION,
    )


def leer_acceso_apelacion(token, segundos):
    try:
        return signing.loads(token, salt=SAL_VERIFICACION_APELACION, max_age=segundos)
    except (signing.BadSignature, TypeError, ValueError):
        return None


def enviar_correo_moderacion(usuario, asunto, cuerpo):
    destinatario = usuario.email.strip()
    if not destinatario:
        logger.warning('Aviso de moderación sin correo para el usuario %s', usuario.pk)
        return

    def enviar():
        try:
            if not send_mail(asunto, cuerpo, settings.DEFAULT_FROM_EMAIL, [destinatario]):
                logger.warning('Correo de moderación sin entregar al usuario %s', usuario.pk)
        except Exception:
            logger.exception('Error enviando correo de moderación al usuario %s', usuario.pk)

    transaction.on_commit(enviar)


def notificar_suspension(perfil):
    query = urlencode({'acceso': firmar_acceso_apelacion(perfil)})
    enlace = f"{settings.REXMARKET_URL_PUBLICA.rstrip('/')}{reverse('solicitar_apelacion')}?{query}"
    enviar_correo_moderacion(
        perfil.usuario, 'Cuenta suspendida en RexMarket',
        f"Tu cuenta en RexMarket fue suspendida.\n\nMotivo: {perfil.motivo_suspension}\n\n"
        f"Solicita una revisión o consulta su estado aquí:\n{enlace}\n\n"
        "El enlace dura 7 días. También puedes acceder a la apelación desde el inicio de sesión.",
    )


def avisar_moderacion(usuario_id, titulo, detalle):
    from usuariosApp.models import AvisoModeracion

    AvisoModeracion.objects.create(usuario_id=usuario_id, titulo=titulo, detalle=detalle)

    def emitir():
        capa = get_channel_layer()
        if capa is not None:
            async_to_sync(capa.group_send)(
                f'notificaciones_{usuario_id}',
                {'type': 'send_notification', 'data': {'type': 'aviso_moderacion'}},
            )

    transaction.on_commit(emitir, robust=True)


def contexto_avisos_moderacion(request):
    from usuariosApp.models import AvisoModeracion

    usuario = request.user
    if not usuario.is_authenticated or usuario.is_staff or usuario.is_superuser:
        return {}
    return {
        'tiene_avisos_moderacion': AvisoModeracion.objects.filter(usuario=usuario, leido=False).exists(),
    }
