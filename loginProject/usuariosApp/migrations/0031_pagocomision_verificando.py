from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('usuariosApp', '0030_vincular_apelacion_a_suspension')]

    operations = [
        migrations.AlterField(
            model_name='pagocomision',
            name='estado',
            field=models.CharField(
                choices=[
                    ('pendiente', 'Pendiente'),
                    ('verificando', 'Verificando pago'),
                    ('pagado', 'Pagado'),
                    ('rechazado', 'Rechazado'),
                ],
                default='pendiente',
                max_length=20,
            ),
        ),
    ]
