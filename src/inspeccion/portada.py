"""La portada de la API: una página para subir una foto o probar con un ejemplo.

Es HTML con un poco de JavaScript, sin librerías. El formulario no envía la página: el
JavaScript llama a /api/v1/inspeccionar, igual que lo haría cualquier otro programa, y
enseña la respuesta.
"""

import html

KAGGLE = (
    "https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product"
)
LICENCIA = "https://creativecommons.org/licenses/by-nc-nd/4.0/deed.es"

ESTILO = """
body { font-family: system-ui, sans-serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem;
       line-height: 1.5; color: #1f2328; }
h1 { font-size: 1.6rem; margin-bottom: .2rem; }
.sub { color: #59636e; margin-top: 0; }
form { display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; margin: 1rem 0; }
button { padding: .45rem 1rem; border: 0; border-radius: 6px; background: #1f6feb; color: #fff;
         font-size: 1rem; cursor: pointer; }
#caja { display: flex; gap: 1rem; align-items: center; min-height: 9rem; margin: 1rem 0;
        padding: 1rem; border: 1px solid #d1d9e0; border-radius: 8px; }
#vista { width: 8rem; height: 8rem; object-fit: cover; border-radius: 6px; background: #f6f8fa; }
#resultado { font-size: 1.1rem; }
.defectuosa { color: #cf222e; font-weight: 600; }
.correcta { color: #1a7f37; font-weight: 600; }
.ejemplos { display: grid; gap: .6rem;
            grid-template-columns: repeat(auto-fill, minmax(6.5rem, 1fr)); }
.ejemplos button { padding: 0; background: none; color: #59636e; font-size: .8rem; }
.ejemplos img { width: 100%; border-radius: 6px; display: block; }
footer { margin-top: 2rem; font-size: .85rem; color: #59636e; }
"""

GUION = """
const vista = document.getElementById("vista");
const resultado = document.getElementById("resultado");
// De 0,9996 a «99,96»: en porcentaje, con coma decimal y hasta dos decimales
const porcentaje = (valor) => (valor * 100).toLocaleString("es", { maximumFractionDigits: 2 });

async function inspeccionar(foto, nombre) {
  if (foto.size > 4 * 1024 * 1024) {
    resultado.textContent = "La foto pasa de 4 MB.";
    return;
  }
  vista.src = URL.createObjectURL(foto);
  resultado.textContent = "Analizando...";
  const datos = new FormData();
  datos.append("foto", foto, nombre);
  const respuesta = await fetch("/api/v1/inspeccionar", { method: "POST", body: datos });
  const json = await respuesta.json();
  if (!respuesta.ok) {
    resultado.textContent = json.error;
    return;
  }
  resultado.innerHTML = `<span class="${json.resultado}">Pieza ${json.resultado}</span><br>` +
    `Probabilidad de defecto: ${porcentaje(json.probabilidad_defecto)} %` +
    ` (umbral: ${porcentaje(json.umbral)} %)`;
}

document.getElementById("formulario").addEventListener("submit", (evento) => {
  evento.preventDefault();
  const archivo = document.getElementById("archivo").files[0];
  if (archivo) inspeccionar(archivo, archivo.name);
});

for (const boton of document.querySelectorAll(".ejemplos button")) {
  boton.addEventListener("click", async () => {
    const foto = await (await fetch(boton.dataset.foto)).blob();
    inspeccionar(foto, boton.dataset.foto.split("/").pop());
  });
}
"""


def pagina(ejemplos: list[str]) -> str:
    """La portada, con un botón por cada foto de la carpeta ejemplos/. Los nombres de las
    fotos son los del conjunto de datos, y dicen si la pieza es defectuosa (cast_def_...)
    o correcta (cast_ok_...)."""
    botones = "\n".join(
        f'<button type="button" data-foto="/ejemplos/{html.escape(nombre)}">'
        f'<img src="/ejemplos/{html.escape(nombre)}" alt="Pieza de ejemplo" loading="lazy">'
        f"es {'defectuosa' if '_def_' in nombre else 'correcta'}</button>"
        for nombre in ejemplos
    )
    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detector de defectos en piezas de fundición</title>
<style>{ESTILO}</style>
</head>
<body>
<h1>Detector de defectos en piezas de fundición</h1>
<p class="sub">Una ResNet18 entrenada con PyTorch, exportada a ONNX y servida con FastAPI.</p>
<p>Sube una foto de un impulsor de bomba sumergible hecho por fundición, tomada desde arriba como
las de los ejemplos, y la red dirá si tiene defectos de fundición, como poros o rebabas. Solo
sabe de esta pieza; con otra, la respuesta no significa nada.</p>
<form id="formulario">
<input type="file" id="archivo" accept="image/*" required>
<button type="submit">Inspeccionar</button>
</form>
<div id="caja">
<img id="vista" alt="">
<div id="resultado">Elige una foto o pulsa en un ejemplo.</div>
</div>
<p>O prueba con una de estas fotos, que la red no vio al entrenar:</p>
<div class="ejemplos">
{botones}
</div>
<footer>
<p>Las métricas del modelo están en <a href="/api/v1/modelo">/api/v1/modelo</a>, y el código,
en <a href="https://github.com/AngelorumCSE/inspeccion-piezas">GitHub</a>. La API se puede probar
desde su documentación, en <a href="/docs">/docs</a>.</p>
<p>Fotos de ejemplo: «casting product image data for quality inspection», de Ravirajsinh
Dabhi, en <a href="{KAGGLE}">Kaggle</a>, con licencia <a href="{LICENCIA}">CC BY-NC-ND 4.0</a>.</p>
</footer>
<script>{GUION}</script>
</body>
</html>
"""
