from django.db import migrations, models


def vincular_pendientes(apps, schema_editor):
    apelacion = apps.get_model('usuariosApp', 'ApelacionSuspension')
    perfil = apps.get_model('usuariosApp', 'Perfil')
    alias = schema_editor.connection.alias
    pendientes = apelacion.objects.using(alias).filter(estado='pendiente')
    for usuario, marca in perfil.objects.using(alias).filter(
        esta_baneado=True, marca_suspension__isnull=False,
    ).values_list('usuario_id', 'marca_suspension').iterator():
        pendientes.filter(usuario_id=usuario, usuario__is_active=False, marca_suspension__isnull=True).update(
            marca_suspension=marca,
        )


class Migration(migrations.Migration):
    dependencies = [('usuariosApp', '0029_conservar_advertencias_previas')]

    operations = [
        migrations.AddField(
            model_name='apelacionsuspension',
            name='marca_suspension',
            field=models.UUIDField(editable=False, null=True),
        ),
        migrations.RunPython(vincular_pendientes, migrations.RunPython.noop),
    ]
