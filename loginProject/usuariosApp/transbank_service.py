import logging
import re
import uuid
from django.conf import settings
from django.urls import reverse
from transbank.common.integration_api_keys import IntegrationApiKeys
from transbank.common.integration_commerce_codes import IntegrationCommerceCodes
from transbank.common.integration_type import IntegrationType
from transbank.common.options import WebpayOptions
from transbank.webpay.webpay_plus.transaction import Transaction

logger = logging.getLogger(__name__)

SIM_TOKEN_RE = re.compile(r'^SIM-[0-9a-f]{24}$')


def es_modo_simulacion():
    """Retorna True solo si la simulación está explícitamente habilitada y producción está apagada."""
    if getattr(settings, 'TRANSBANK_PRODUCTION', False):
        return False
    return bool(getattr(settings, 'TRANSBANK_MODO_SIMULACION', False))


def _obtener_transaccion_tbk():
    es_prod = bool(getattr(settings, 'TRANSBANK_PRODUCTION', False))
    commerce_code = (getattr(settings, 'TRANSBANK_COMMERCE_CODE', '') or '').strip()
    api_key = (getattr(settings, 'TRANSBANK_API_KEY', '') or '').strip()

    if es_prod:
        if not commerce_code or not api_key:
            raise RuntimeError("Credenciales de producción de Transbank no configuradas.")
        if (
            commerce_code == IntegrationCommerceCodes.WEBPAY_PLUS
            or api_key == IntegrationApiKeys.WEBPAY
        ):
            raise RuntimeError("No se permiten credenciales de integración en modo producción.")
        env_type = IntegrationType.LIVE
    else:
        commerce_code = commerce_code or IntegrationCommerceCodes.WEBPAY_PLUS
        api_key = api_key or IntegrationApiKeys.WEBPAY
        env_type = IntegrationType.TEST

    return Transaction(WebpayOptions(commerce_code, api_key, env_type))


def iniciar_transaccion_webpay(request, pago_obj, return_view_name='retorno_pago_comision'):
    """
    Inicia una transacción en Webpay Plus (Integración Real o Simulada)
    tanto para comisiones de publicación como para planes de destacado VIP.
    Retorna (url_redireccion, token_ws).
    """
    return_url = request.build_absolute_uri(reverse(return_view_name))
    if getattr(settings, 'TRANSBANK_PRODUCTION', False) and return_url.startswith('http://'):
        return_url = 'https://' + return_url[len('http://'):]

    if es_modo_simulacion():
        token_simulado = f"SIM-{uuid.uuid4().hex[:24]}"
        url_simulador = reverse('simulador_webpay', kwargs={'token_ws': token_simulado})
        return url_simulador, token_simulado

    monto = getattr(pago_obj, 'monto_comision', None)
    if monto is None:
        monto = getattr(pago_obj, 'monto', None)
    if monto is None:
        raise ValueError("El objeto de pago no tiene un monto definido.")

    monto_entero = int(round(float(monto)))
    if monto_entero < 50:
        raise ValueError("El monto mínimo para operar con Webpay Plus es de $50 CLP.")

    buy_order = str(getattr(pago_obj, 'buy_order', '') or '').strip()[:26]
    if not buy_order:
        raise ValueError("El objeto de pago no posee un buy_order válido.")

    usuario_obj = getattr(pago_obj, 'vendedor', None) or getattr(pago_obj, 'usuario', None)
    if not usuario_obj or not getattr(usuario_obj, 'id', None):
        raise ValueError("El objeto de pago no posee un usuario asociado.")

    try:
        tx = _obtener_transaccion_tbk()
        response = tx.create(
            buy_order=buy_order,
            session_id=f"USR-{usuario_obj.id}"[:61],
            amount=monto_entero,
            return_url=return_url,
        )
        if not isinstance(response, dict) or not response.get('url') or not response.get('token'):
            raise ValueError("Respuesta incompleta de Webpay Plus al crear la transacción.")
        return response['url'], response['token']
    except Exception:
        logger.exception(f"Error iniciando transacción Webpay (buy_order={buy_order})")
        raise


def confirmar_transaccion_webpay(
    token_ws,
    resultado_simulado='aprobado',
    expected_buy_order=None,
    expected_amount=None,
    expected_session_id=None,
    solo_consultar=False,
):
    """Confirma un retorno normal o consulta un intento anterior sin repetir el commit."""
    token_limpio = str(token_ws or '').strip()
    pendiente = {
        'estado': 'pendiente',
        'aprobado': False,
        'detalle': 'No se pudo determinar el estado de la transacción en Webpay.',
        'authorization_code': None,
    }
    if not token_limpio or len(token_limpio) > 128:
        return pendiente

    if es_modo_simulacion():
        if not SIM_TOKEN_RE.match(token_limpio):
            return pendiente
        if solo_consultar:
            return {**pendiente, 'estado_webpay': 'INITIALIZED'}
        aprobado = resultado_simulado == 'aprobado'
        return {
            'estado': 'aprobado' if aprobado else 'rechazado',
            'aprobado': aprobado,
            'detalle': 'Pago aprobado en el simulador' if aprobado else 'Pago rechazado en el simulador',
            'authorization_code': f"SIM-{uuid.uuid4().hex[:6].upper()}" if aprobado else None,
        }

    try:
        tx = _obtener_transaccion_tbk()
        if solo_consultar:
            response = tx.status(token=token_limpio)
        else:
            try:
                response = tx.commit(token=token_limpio)
            except Exception:
                logger.warning('Commit Webpay sin respuesta (buy_order=%s); consultando estado.', expected_buy_order)
                response = tx.status(token=token_limpio)
        if not isinstance(response, dict):
            raise ValueError("Respuesta inesperada de Webpay Plus al confirmar la transacción.")

        if (
            (expected_buy_order is not None and response.get('buy_order') != str(expected_buy_order).strip()[:26])
            or (expected_session_id is not None and response.get('session_id') != str(expected_session_id).strip()[:61])
            or (expected_amount is not None and float(response.get('amount')) != int(expected_amount))
        ):
            logger.error('Webpay devolvió datos que no coinciden con el pago (buy_order=%s).', expected_buy_order)
            return pendiente

        estado_webpay = response.get('status')
        codigo = response.get('response_code')
        if estado_webpay in ('AUTHORIZED', 'CAPTURED') and codigo in (0, '0'):
            estado = 'aprobado'
        elif estado_webpay in ('FAILED', 'REVERSED', 'NULLIFIED'):
            estado = 'rechazado'
        else:
            return {**pendiente, 'estado_webpay': estado_webpay}

        return {
            'estado': estado,
            'aprobado': estado == 'aprobado',
            'detalle': f"Estado Webpay: {estado_webpay} (Código {codigo})",
            'authorization_code': response.get('authorization_code'),
        }
    except Exception as exc:
        logger.error('Error consultando Webpay (buy_order=%s, tipo=%s).', expected_buy_order, type(exc).__name__)
        return pendiente
