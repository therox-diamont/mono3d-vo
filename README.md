# Mono3D-VO — Reconstruction 3D Monoculaire Temps Réel (100 % Géométrique)

Pipeline modulaire d'**odométrie visuelle (VO)** et de **reconstruction 3D clairsemée (*sparse*)** à partir d'une seule caméra standard, **100 % géométrique (Zéro IA / Deep Learning)**, conçu dès la V1 Python avec des structures de données contiguës **`SoA` (*Structure of Arrays*)** et une **empreinte mémoire strictement bornée $\mathcal{O}(1)$** en vue d'un portage direct vers **CPU ARM embarqué** (Raspberry Pi 4/5, Cortex-A + NEON).

Document d'architecture complet : [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## Caractéristiques clés (V1 Python orientée ARM)

- **Fonctionne immédiatement sans calibration préalable** : si `configs/camera_intrinsics.yaml` est absent, le moteur génère automatiquement un modèle sténopé par défaut ($\text{HFOV} = 62^\circ$, $D = \mathbf{0}$). Dès que vous souhaitez calibrer votre webcam, lancez [`tools/calibrate_camera.py`](./tools/calibrate_camera.py).
- **Frontend 2D cache-friendly** : détection **FAST-9** sur grille spatiale $8 \times 6$ (grille d'occupation $\mathcal{O}(1)$, max 360 pistes) + flux optique pyramidal **KLT** à vérification *Forward-Backward* ($< 1.0\text{ px}$) + dé-distorsion *sparse* uniquement sur les coordonnées 2D.
- **Géométrie & Optimisation locale** :
  - Initialisation monoculaire à 2 vues protégée contre les rotations pures (chiralité bilatérale $\ge 85\%$, parallaxe $\ge 1.5^\circ$, normalisation d'échelle canonique $Z_{\text{med}} = 1.0$).
  - Suivi 3D-2D `AP3P RANSAC` + **Motion-only BA** (`solvePnPRefineLM`) à chaque trame.
  - **Local Bundle Adjustment** à Jacobienne creuse (perte robuste de Huber) sur fenêtre glissante avec verrouillage des Keyframes d'ancrage (bloque la dérive de jauge 7-DoF / échelle monoculaire).
- **Mémoire 3D bornée en continu** : pool `SoA` pré-alloué de `2 048` points actifs avec **période de probation** (élimine $>90\%$ des points aberrants) + table **Spatial Voxel Hash LRU** bornée à `32 768` voxels + fenêtre de `10` Keyframes.
- **Viewer 3D WebGL découplé (zéro dépendance CDN)** : serveur HTTP threadé alimenté par un slot atomique *drop-oldest* (`maxsize=1`) n'imposant aucun blocage au moteur géométrique.

---

## Installation rapide (Environnement `.venv` & VS Code)

### Linux / WSL / VM
```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1
```

> Sous **VS Code**, le dossier inclut `.vscode/settings.json` (sélection automatique de `.venv` et de `pytest`) ainsi que `.vscode/launch.json` (**F5** pour lancer directement la webcam PC, la scène 3D synthétique WebGL ou le benchmark).

## Utilisation

### 1. Lancer en direct sur la webcam de votre PC + Viewer 3D WebGL
```bash
python -m mono3d.cli --source 0 --port 8765
```
Ouvrez ensuite **`http://localhost:8765`** dans votre navigateur (déplacez légèrement la caméra en translation au démarrage pour franchir le seuil de parallaxe d'initialisation).

### 2. Lancer sur la scène architecturale 3D synthétique temps réel (sans webcam)
```bash
python -m mono3d.cli --source synthetic --loop --port 8765
```

### 3. Lancer le benchmark sur votre webcam PC (ou scène synthétique auto)
```bash
# Benchmark en direct sur la webcam du PC (ex: 450 trames ~ 15 s) :
python benchmarks/run_benchmark.py --source 0 --frames 450

# Détection auto (webcam 0 si branchée, sinon hall 3D synthétique avec calcul d'erreur ATE Sim(3)) :
python benchmarks/run_benchmark.py
```

### 4. Calibrer la webcam plus tard (Damier)
```bash
python tools/calibrate_camera.py --webcam 0 --cols 9 --rows 6 --square-mm 25.0
```
Cela génère automatiquement `configs/camera_intrinsics.yaml`, qui sera détecté au prochain lancement.

### 5. Exécuter les tests unitaires et d'intégration
```bash
python -m pytest
```
