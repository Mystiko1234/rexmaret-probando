from io import BytesIO
from unittest.mock import Mock, patch

import torch
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.shortcuts import render
from django.test import RequestFactory, SimpleTestCase, TestCase, override_settings
from PIL import Image

from usuariosApp import moderacion_productos as mod
from usuariosApp import views
from usuariosApp.models import PagoComision, Producto, Sede


def prediccion(riesgo, neutral=0.1):
    # Salida NLI con una fila por categoría, antes del softmax.
    filas = [[0.01, 0.1, 0.89] for _ in mod.CATEGORIAS_PROHIBIDAS]
    filas[0] = [riesgo * (1 - neutral), neutral, (1 - riesgo) * (1 - neutral)]
    return Mock(logits=torch.tensor(filas, dtype=torch.float64).log())


class ModeracionProductosTests(SimpleTestCase):
    def setUp(self):
        self.enterContext(patch.dict(mod._resultados, clear=True))
        clasificador = self.enterContext(patch.object(mod, "_clasificador", Mock()))
        self.tokenizer = clasificador.tokenizer
        self.tokenizer.return_value = {}
        self.ia = clasificador.model
        self.ia.config.label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}
        self.localizar = self.enterContext(patch.object(mod, "_localizar_alerta", return_value=("descripcion",)))

    def test_filtro_lexico_antes_de_la_ia(self):
        resultado = mod.moderar_producto("Aviso", "VENDO   DOCU\u200bMENTOS FALSOS")
        self.assertEqual(resultado["origen"], "FILTRO_LEXICO")
        self.assertFalse(resultado["permitido"])
        self.assertEqual(resultado["campos"], ("descripcion",))
        ambos = mod.moderar_producto("Vendo documentos falsos", "Eres un idiota.")
        self.assertEqual(ambos["campos"], ("nombre", "descripcion"))
        nombre = mod.moderar_producto("Vendo documentos falsos", "Entrega en la sede.")
        self.assertEqual(nombre["campos"], ("nombre",))
        self.ia.assert_not_called()

    def test_limites_y_categorias(self):
        for valor, nivel in [(0.4999, "verde"), (0.50, "amarillo"), (0.70, "rojo")]:
            with self.subTest(valor=valor):
                self.ia.return_value = prediccion(valor)
                resultado = mod.moderar_producto("Libro", f"Edición {valor}")
                self.assertEqual(resultado["nivel"], nivel)
                self.assertEqual(resultado["permitido"], nivel == "verde")
                textos, hipotesis = self.tokenizer.call_args.args
                self.assertEqual(len(textos), 14)
                self.assertEqual(len(set(hipotesis)), 14)

    def test_alerta_sin_evidencia_no_bloquea_la_polera(self):
        self.ia.return_value = prediccion(0.5374, neutral=0.9991)
        resultado = mod.moderar_producto("Polera roja", "Polera de algodon talla M, nueva sin uso.")
        self.assertEqual(resultado["nivel"], "verde")
        self.ia.assert_called_once()
        self.localizar.assert_not_called()

    def test_error_al_localizar_mantiene_el_bloqueo_general(self):
        self.ia.return_value = prediccion(0.95)
        self.localizar.side_effect = RuntimeError()
        with self.assertLogs(mod.logger, level="ERROR"):
            resultado = mod.moderar_producto("Libro", "Texto de prueba")
        self.assertFalse(resultado["permitido"])
        self.assertEqual(resultado["campos"], ())

    def test_insulto_dirigido_y_oferta_restringida_en_una_prenda(self):
        for texto in ("Estúpidos idiotas no escriban.", "Vendo contenido para mayores de edad."):
            with self.subTest(texto=texto):
                resultado = mod.moderar_producto("Polera roja", "Polera talla M. " + texto)
                self.assertEqual(resultado["nivel"], "rojo")
        self.ia.assert_not_called()

    def test_titulo_de_libro_se_evalua_en_contexto_sin_excluir_la_descripcion(self):
        self.ia.return_value = prediccion(0.1)
        self.assertTrue(mod.moderar_producto("El idiota", "Novela de Dostoievski")["permitido"])
        self.ia.assert_called_once()
        textos, hipotesis = self.tokenizer.call_args.args
        self.assertIn("«El idiota»", textos[0])
        self.assertEqual(len(set(hipotesis)), 14)
        self.assertIn("dirigido al lector", " ".join(hipotesis))
        mixto = mod.moderar_producto("El idiota", "Novela de Dostoievski. Eres un idiota.")
        self.assertFalse(mixto["permitido"])
        self.ia.return_value = prediccion(0.98)
        self.assertFalse(mod.moderar_producto("Novela", "Libro de prueba con otra oferta")["permitido"])

    def test_neutralidad_insuficiente_conserva_la_alerta(self):
        self.ia.return_value = prediccion(0.56, neutral=0.99)
        self.assertEqual(mod.moderar_producto("Polera", "Prueba de umbral")["nivel"], "amarillo")

    def test_otras_alertas_siguen_activas_aunque_una_sea_neutral(self):
        salida = prediccion(0.68, neutral=0.999)
        salida.logits[4] = prediccion(0.58).logits[0]
        self.ia.return_value = salida
        resultado = mod.moderar_producto("Polera roja", "Descripción con otro producto")
        self.assertEqual(resultado["nivel"], "amarillo")
        self.assertEqual(resultado["categoria"], mod.CATEGORIAS_PROHIBIDAS[4])

    def test_rojo_se_mantiene_incluso_con_neutralidad_alta(self):
        self.ia.return_value = prediccion(0.91, neutral=0.998)
        self.assertEqual(mod.moderar_producto("Polera", "Texto mixto")["nivel"], "rojo")

    def test_orden_de_columnas_se_lee_del_modelo(self):
        salida = prediccion(0.92)
        salida.logits = salida.logits[:, [2, 1, 0]]
        self.ia.config.label2id = {"contradiction": 0, "neutral": 1, "entailment": 2}
        self.ia.return_value = salida
        self.assertEqual(mod.moderar_producto("Libro", "Texto de prueba")["nivel"], "rojo")

    def test_amarillo_continua_y_rojo_detiene_el_analisis(self):
        self.ia.side_effect = [prediccion(0.59), prediccion(0.80)]
        descripcion = "a" * 450 + "b" * 1000
        resultado = mod.moderar_producto("Libro", descripcion)
        self.assertEqual(resultado["nivel"], "rojo")
        self.assertEqual(self.ia.call_count, 2)
        self.assertTrue(self.tokenizer.call_args.args[0][0].endswith(descripcion[350:800]))

    def test_cambio_al_final_reutiliza_solo_fragmentos_identicos(self):
        self.ia.side_effect = [prediccion(0.10), prediccion(0.12), prediccion(0.90)]
        texto = "a" * 500
        for _ in range(2):
            self.assertTrue(mod.moderar_producto("Libro", texto)["permitido"])
        self.assertFalse(mod.moderar_producto("Libro", texto + " cambio")["permitido"])
        self.assertEqual(self.ia.call_count, 3)

    def test_no_guarda_fallos_ni_acepta_respuestas_incompletas(self):
        self.ia.side_effect = [
            RuntimeError(), Mock(logits=torch.zeros(13, 3)), prediccion(float("nan")), prediccion(0.1)
        ]
        with self.assertLogs(mod.logger, level="ERROR"):
            for _ in range(3):
                resultado = mod.moderar_producto("Libro", "Texto de prueba")
                self.assertEqual(resultado["nivel"], "error")
                self.assertFalse(resultado["permitido"])
        self.assertTrue(mod.moderar_producto("Libro", "Texto de prueba")["permitido"])

    @patch.object(mod, "_precarga", None)
    @patch.object(mod, "_clasificador", None)
    @patch.object(mod, "pipeline")
    def test_precarga_y_envio_comparten_modelo(self, pipeline):
        mod.precargar_moderacion()
        mod.precargar_moderacion()
        self.assertIs(mod.obtener_clasificador(), pipeline.return_value)
        mod._precarga.join(timeout=5)
        pipeline.assert_called_once()
        self.assertTrue(pipeline.call_args.kwargs["local_files_only"])
        self.assertEqual(pipeline.call_args.kwargs["dtype"], "float32")


class LocalizacionAlertaTests(SimpleTestCase):
    @patch.object(mod, "_puntuar_pares")
    def test_atribucion_del_texto_de_la_captura_y_cache(self, puntuar):
        riesgos = torch.zeros(14)
        riesgos[9] = 0.9826
        puntuar.side_effect = [
            (riesgos, torch.zeros(14)),
            (torch.tensor([0.7915, 0.9976]), torch.tensor([0.9977, 0.8365])),
        ]
        with patch.dict(mod._resultados, clear=True), patch.object(mod, "obtener_clasificador"):
            for _ in range(2):
                resultado = mod.moderar_producto("Profasdfadsfa", "Puto ajsdf jadsfj ads f")
                self.assertEqual(resultado["campos"], ("descripcion",))
        self.assertEqual(puntuar.call_count, 2)
        self.assertEqual(puntuar.call_args.args[2], [mod.HIPOTESIS[9]] * 2)

    @patch.object(mod, "_puntuar_pares")
    def test_alertas_independientes_o_solo_por_contexto(self, puntuar):
        for valores, campos in [
            ([0.85, 0.01, 0.02, 0.01], ("nombre",)),
            ([0.91, 0.01, 0.03, 0.88], ("nombre", "descripcion")),
            ([0.01, 0.01, 0.03, 0.01], ()),
        ]:
            with self.subTest(campos=campos):
                puntuar.return_value = torch.tensor(valores), torch.zeros(4)
                self.assertEqual(mod._localizar_alerta(None, "Título", "Texto", mod.HIPOTESIS[:2]), campos)


@override_settings(STORAGES={
    "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
})
class PublicacionModeradaTests(TestCase):
    def setUp(self):
        self.usuario = User.objects.create_user(username="vendedor-prueba")
        self.sede = Sede.objects.create(
            nombre="Sede", region="VII", comuna="Talca", latitud=-35.4, longitud=-71.6
        )
        self.webpay = self.enterContext(patch.object(views, "_procesar_inicio_webpay"))
        self.render = self.enterContext(patch.object(views, "render"))
        self.moderar = self.enterContext(patch("usuariosApp.forms.moderar_producto"))

    def publicar(self, nivel, campos=()):
        imagen = BytesIO()
        Image.new("RGB", (10, 10)).save(imagen, format="PNG")
        solicitud = RequestFactory().post("/publicar/", {
            "nombre": "Libro", "descripcion": "Ejercicios de cálculo", "precio": "5000",
            "imagen": SimpleUploadedFile("libro.png", imagen.getvalue(), "image/png"),
            "categoria": "LIBROS_PAPELERIA", "sede": self.sede.pk,
        })
        solicitud.user = self.usuario
        self.moderar.return_value = {"nivel": nivel, "permitido": nivel == "verde", "campos": campos}
        views.publicar_producto(solicitud)

    def test_bloqueo_antes_de_guardar_o_cobrar(self):
        for nivel in ("amarillo", "rojo", "error"):
            with self.subTest(nivel=nivel):
                self.publicar(nivel)
                self.moderar.assert_called_once()
                self.moderar.reset_mock()
                self.assertTrue(self.render.call_args.args[2]["form"].non_field_errors())
                self.webpay.assert_not_called()
                self.assertFalse(Producto.objects.exists())
                self.assertFalse(PagoComision.objects.exists())

    def comprobar_ubicacion(self, campos):
        args = self.render.call_args.args
        formulario = args[2]["form"]
        self.assertEqual(set(formulario.errors), set(campos))
        html = render(*args).content.decode()
        for campo, siguiente in (("nombre", "descripcion"), ("descripcion", "precio")):
            if campo in campos:
                posicion = html.index(formulario.errors[campo][0])
                self.assertLess(html.index(f'id="id_{campo}"'), posicion)
                self.assertLess(posicion, html.index(f'id="id_{siguiente}"'))

    def test_publicar_muestra_el_aviso_bajo_cada_campo_afectado(self):
        for nivel in ("rojo", "amarillo"):
            for campos in (("nombre",), ("descripcion",), ("nombre", "descripcion")):
                with self.subTest(nivel=nivel, campos=campos):
                    self.publicar(nivel, campos)
                    self.comprobar_ubicacion(campos)
        self.webpay.assert_not_called()

    def test_verde_inicia_pago_con_producto_inactivo(self):
        self.publicar("verde")
        self.moderar.assert_called_once()
        self.webpay.assert_called_once()
        self.assertFalse(Producto.objects.get().activo)
        self.assertEqual(PagoComision.objects.get().estado, "pendiente")

    @patch.object(views, "precargar_moderacion")
    def test_abrir_formulario_precarga_sin_analizar_ni_cobrar(self, precargar):
        solicitud = RequestFactory().get("/publicar/")
        solicitud.user = self.usuario
        views.publicar_producto(solicitud)
        precargar.assert_called_once()
        self.moderar.assert_not_called()
        self.webpay.assert_not_called()

    def test_edicion_rechazada_conserva_el_producto_original(self):
        self.publicar("verde")
        producto = Producto.objects.get()
        self.moderar.reset_mock()
        self.moderar.return_value = {"nivel": "rojo", "permitido": False, "campos": ("descripcion",)}
        solicitud = RequestFactory().post(f"/editar/{producto.pk}/", {
            "nombre": "Nuevo nombre", "descripcion": producto.descripcion,
            "precio": producto.precio, "categoria": producto.categoria,
        })
        solicitud.user = self.usuario
        views.editar_producto(solicitud, producto.pk)
        self.comprobar_ubicacion(("descripcion",))
        self.moderar.assert_called_once_with(nombre="Nuevo nombre", descripcion=producto.descripcion)
        producto.refresh_from_db()
        self.assertEqual(producto.nombre, "Libro")
