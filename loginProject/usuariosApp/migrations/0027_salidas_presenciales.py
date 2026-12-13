from django.db import migrations, models


def recuperar_salidas(apps, schema_editor):
    Pedido = apps.get_model('usuariosApp', 'Pedido')
    Message = apps.get_model('usuariosApp', 'Message')
    db = schema_editor.connection.alias
    activos = Pedido.objects.using(db).filter(
        tipo_entrega='presencial', estado__in=['en_camino', 'en_sitio']
    )
    for pedido in activos.iterator():
        mensajes = Message.objects.using(db).filter(
            conversation_id=pedido.conversacion_id,
            timestamp__gte=pedido.fecha_creacion,
            content='🚶 Voy en camino al punto de encuentro.',
        ).order_by('timestamp')
        for rol in ('comprador', 'vendedor'):
            salida = mensajes.filter(sender_id=getattr(pedido, rol + '_id')).first()
            if salida:
                setattr(pedido, 'salida_' + rol, salida.timestamp)
        pedido.save(using=db, update_fields=['salida_comprador', 'salida_vendedor'])


class Migration(migrations.Migration):
    dependencies = [('usuariosApp', '0026_alter_pagocomision_producto')]
    operations = [
        migrations.AddField(model_name='pedido', name='salida_comprador',
                            field=models.DateTimeField(null=True, blank=True)),
        migrations.AddField(model_name='pedido', name='salida_vendedor',
                            field=models.DateTimeField(null=True, blank=True)),
        migrations.RunPython(recuperar_salidas, migrations.RunPython.noop),
    ]
