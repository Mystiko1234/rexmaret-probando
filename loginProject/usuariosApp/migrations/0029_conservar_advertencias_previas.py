from django.db import migrations
from django.db.models import Count, Q


def conservar_advertencias_previas(apps, schema_editor):
    perfil = apps.get_model('usuariosApp', 'Perfil')
    advertencia = apps.get_model('usuariosApp', 'Advertencia')
    alias = schema_editor.connection.alias
    pendientes = []
    perfiles = perfil.objects.using(alias).filter(advertencias__gt=0).annotate(
        activas=Count('usuario__advertencias_individuales', filter=Q(usuario__advertencias_individuales__fecha_retiro__isnull=True)),
    )
    for usuario_id, cantidad, activas in perfiles.values_list(
        'usuario_id', 'advertencias', 'activas',
    ).iterator():
        for _ in range(cantidad - activas):
            pendientes.append(advertencia(
                usuario_id=usuario_id,
                motivo='Advertencia anterior al nuevo historial. Se muestra la fecha de incorporación; el motivo original no está disponible.',
            ))
            if len(pendientes) >= 500:
                advertencia.objects.using(alias).bulk_create(pendientes)
                pendientes.clear()
    if pendientes:
        advertencia.objects.using(alias).bulk_create(pendientes)


class Migration(migrations.Migration):
    dependencies = [('usuariosApp', '0028_flujo_moderacion')]

    operations = [
        migrations.RunPython(conservar_advertencias_previas, migrations.RunPython.noop),
    ]
