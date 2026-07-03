#!/usr/bin/env bash
# setup.sh — Configuración del entorno de desarrollo
set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   Go2 Vision System — Setup          ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Python check
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 no encontrado."
  exit 1
fi
echo "✅ Python $(python3 --version)"

# Virtual env
if [ ! -d ".venv" ]; then
  echo "📦 Creando entorno virtual..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# Dependencias
echo "📥 Instalando dependencias..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# .env
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "📄 .env creado desde .env.example — editalo si es necesario."
fi

echo ""
echo "╔══════════════════════════════════════╗"
echo "║  ✅ Listo!                           ║"
echo "╚══════════════════════════════════════╝"
echo ""
echo "Activar entorno (cada sesión nueva):"
echo "  source .venv/bin/activate"
echo ""
echo "Próximos pasos:"
echo "  1. Agregar imágenes:"
echo "       python scripts/add_images.py --dir ./fotos --class broken_thing"
echo "  2. Entrenar:"
echo "       python scripts/train.py"
echo "  3. Iniciar sistema:"
echo "       python main.py"
echo "       → http://localhost:5000"
echo ""
