# Architecture Technique — Reconstruction 3D Monoculaire Temps Réel (100 % Géométrique)

**Cible matérielle V2 retenue :** Profil 1 — **CPU ARM Embarqué** (Raspberry Pi 4/5, Cortex-A72/A76, SIMD NEON)  
**Configuration V1 validée :** Prototype Python modulaire (`SoA`), webcam non calibrée (modèle sténopé heuristique par défaut + outil de calibration damier différée), **Local Bundle Adjustment** actif sur fenêtre glissante, et **Viewer 3D WebGL découplé**.

---

## 1. Architecture modulaire du pipeline (Python $\rightarrow$ C++ ARM)

### 1.1 Découplage temps réel en trois boucles

1. **Boucle Temps Réel Critique — Frontend & Suivi 6-DoF (`20–30 FPS`, budget $< 33.3\text{ ms}$)** : Acquisition non-bloquante, pyramide d'images, suivi KLT Forward-Backward, redétection FAST-9 sur grille $8\times 6$, dé-distorsion sparse des coordonnées 2D, et estimation de pose `PnP RANSAC + Raffinement Levenberg-Marquardt` (*Motion-only BA*).
2. **Étape Événementielle — Mapping & Local BA (`2–5 Hz`, sur insertion de Keyframe)** : Triangulation linéaire DLT entre Keyframes, filtrage géométrique strict, mise en probation des points 3D, **Local Bundle Adjustment** creux sur fenêtre glissante (avec jauge d'échelle verrouillée), et consolidation dans une table de hachage spatiale de voxels à capacité fixe (`32 768` voxels).
3. **Visualisation WebGL Découplée (`15–30 Hz`, impact nul sur le moteur)** : Échange par slot atomique *drop-oldest* (`maxsize=1`) vers un serveur HTTP/WebSocket exposant le nuage 3D, le frustum caméra, la trajectoire, l'image de suivi 2D et la télémétrie CPU/RAM dans un dashboard WebGL.

```mermaid
flowchart LR
    subgraph M1["M1. Acquisition & Calibration"]
        CAM["Webcam PC / Vidéo / Scène Synthétique"] --> GRAY["FramePacket (uint8 640x480)"]
        INTR["Intrinsèques (Heuristique FOV ou YAML)"] --> UNDIST["Undistort Sparse 2D"]
    end

    subgraph M2["M2. Frontend 2D (Profil ARM)"]
        GRAY --> PYR["Pyramide 3 niveaux (15x15)"]
        PYR --> KLT["KLT Forward-Backward (< 1.0 px)"]
        KLT --> FAST["FAST-9 sur Grille 8x6 (max 360 pts)"]
        FAST --> UNDIST
    end

    subgraph M3["M3. Géométrie & Pose (VO)"]
        UNDIST --> FSM{"Machine à États"}
        FSM -->|"INIT"| BOOT["Bootstrap 2-Vues (E + Chiralité + Z_med=1)"]
        FSM -->|"TRACKING"| PNP["AP3P RANSAC + Motion-only BA (LM)"]
        PNP --> KFPOL{"Politique Keyframe"}
    end

    subgraph M4M5["M4. Triangulation & M5. Carte Bornée"]
        BOOT --> TRI["Triangulation DLT + Filtres Parallaxe"]
        KFPOL -->|"Nouvelle KF"| TRI
        TRI --> PROB["Slots Actifs SoA (2048 max, Probation)"]
        PROB --> LBA["Local Bundle Adjustment (Jac. Creuse)"]
        LBA --> VOX["Voxel Hash LRU Fixe (32 768 voxels)"]
        PROB -->|"Points 3D Actifs"| PNP
    end

    subgraph M6["M6. Visualisation WebGL Découplée"]
        PNP -.->|"Drop-Oldest Slot"| WEB["Serveur Télémétrie + Viewer 3D WebGL"]
        VOX -.->|"Snapshot Borné"| WEB
    end
```

### 1.2 Contrats de données `SoA` (*Structure of Arrays*) pour portage C++ sans refonte

Aucun objet Python métier (`Point3D`, `Feature`) ne traverse les frontières de modules. Les échanges utilisent des tableaux contigus typés (`C-contiguous`) directement transposables en `std::span` / `Eigen::Map` :

| Structure (`contracts.py`) | Champs & Types Mémoire | Équivalent C++17 (V2 ARM) |
|---|---|---|
| `CameraIntrinsics` | `K: float64[3,3]`, `dist: float64[5]`, `is_calibrated: bool` | `struct CameraIntrinsics { Eigen::Matrix3d K; double dist[5]; bool calibrated; };` |
| `FramePacket` | `frame_id: uint64`, `timestamp_ns: int64`, `gray: uint8[H,W]` | `struct FramePacket { uint64_t id; int64_t ts_ns; cv::Mat gray; };` |
| `FeatureTracks` | `track_ids: int32[N]`, `uv_px: float32[N,2]`, `xy_norm: float32[N,2]`, `ages: uint16[N]` | `struct FeatureTracksSoA` sur `std::array<..., MAX_TRACKS>` (`MAX_TRACKS = 384`) |
| `ActiveMapSoA` | `xyz_w: float32[2048,3]`, `track_id: int32[2048]`, `state: uint8[2048]`, `vis_cnt: uint16[2048]`, `inl_cnt: uint16[2048]` | Pool statique pré-alloué (`~36 Ko` tenant intégralement dans le cache L1/L2 d'un Cortex-A72/A76) |
| `VoxelHashMap` | Clés entières `(ix, iy, iz)` quantifiées $\rightarrow$ centroïde `float32[3]`, intensité `uint8`, `last_seen: uint32` | Table de hachage ouverte à adressage linéaire de `32 768` entrées (`~1.2 Mo` fixe, zéro `malloc`) |

---

## 2. Synthèse des choix techniques pour la cible ARM (Profil 1) vs Alternatives

| Étape | Choix retenu (V1 Python $\rightarrow$ V2 ARM Cortex-A) | Justification face aux contraintes FPS & RAM | Alternatives écartées ou réservées |
|---|---|---|---|
| **Calibration** | **Heuristique sténopé auto** ($\text{HFOV} \approx 62^\circ$, $D=0$) + **outil damier différé** + `undistortPoints` sparse | Permet de tester immédiatement n'importe quelle webcam PC sans fichier YAML, tout en économisant $90\%$ du coût d'un `cv::remap` plein écran une fois calibrée. | `cv::remap` dense sur toute l'image (trop gourmand en bande passante mémoire sur RPi). |
| **Features** | **FAST-9** avec bucketing spatial sur grille **$8 \times 6$** (`max 360` pistes) | $< 1.5\text{ ms}$, distribution spatiale uniforme évitant que tous les points s'agglutinent sur un seul objet texturé (vital pour conditionner le PnP). | `AKAZE` (trop lent : $>30\text{ ms}$), `ORB` à chaque trame (inutilement coûteux en flux vidéo continu 30 FPS). |
| **Suivi 2D** | **KLT Pyramidal** (3 niveaux, patch $15\times 15$) + filtre **Forward-Backward** ($< 1.0\text{ px}$) | Précision sub-pixellique ($\sim 0.15\text{ px}$) indispensable pour trianguler proprement à faible parallaxe ; rejet immédiat des dérives sur bords d'occultation. | `BFMatcher` Hamming trame-à-trame (bruit de quantification pixel, coût supérieur). |
| **Pose 6-DoF** | `AP3P` RANSAC + **Motion-only BA** (`solvePnPRefineLM`) | Estimation robuste aux outliers en $< 1.5\text{ ms}$ tout en propageant l'échelle métrique interne de la carte 3D. | Odométrie 2D-2D `findEssentialMat` continue (perd l'échelle entre chaque trame et diverge à l'arrêt). |
| **Optimisation Locale** | **Local Bundle Adjustment creux** (perte robuste de Huber, Jacobienne creuse explicite) sur fenêtre de Keyframes | Réduit drastiquement la dérive angulaire et d'échelle. Verrouille les plus anciennes Keyframes de la fenêtre pour figer la jauge 7-DoF ($SE(3) + \text{échelle}$). | BA global sur toute l'histoire (croissance non bornée en CPU et RAM). |
| **Mémoire 3D** | **Pool actif `SoA` (`2048` pts) + Voxel Hash LRU (`32 768` voxels)** | Empreinte RAM strictement constante $\mathcal{O}(1)$ en fonctionnement continu sur des heures (`< 25 Mo` hors interpréteur). | `OctoMap` (surcharge pointeurs/cache-misses pour du *sparse*), liste infinie de points. |

---

## 3. Gestion des limites inhérentes au monoculaire

1. **Fonctionnement sans calibration préalable & impact connu** :
   - En l'absence de `configs/camera_intrinsics.yaml`, le module `calibration.py` construit automatiquement $K$ à partir de la résolution capturée $(W, H)$ et d'un angle de champ horizontal standard de webcam ($\text{HFOV} = 62^\circ \Rightarrow f_x = f_y = \frac{W}{2 \tan(31^\circ)} \approx 0.832 \times W$, $c_x = W/2, c_y = H/2$, $D = \mathbf{0}$).
   - Le pipeline fonctionne immédiatement en temps réel ; une légère courbure globale de la carte peut apparaître sur les bords si l'optique réelle présente une forte distorsion radiale, qui disparaîtra dès l'exécution de `python tools/calibrate_camera.py`.
2. **Initialisation sans dégénérescence (*Bootstrapping*)** :
   - Exige $\ge 80$ correspondances suivies depuis la trame de référence, un déplacement médian $\ge 22\text{ px}$, un ratio de chiralité ($Z_0 > 0 \land Z_1 > 0$) $\ge 85\%$, et une parallaxe médiane $\ge 1.5^\circ$.
   - Normalise immédiatement la carte initiale et la translation par la profondeur médiane $Z_{\text{med}} = 1.0$.
3. **Verrouillage de l'échelle et rejet de la « poussière 3D »** :
   - Chaque nouveau point 3D triangulé entre Keyframes ($Z > 0$, parallaxe $\ge 1.2^\circ$, erreur de reprojection $< 2.0\text{ px}$) naît en état `PROBATION`. Il n'intègre le `VoxelHashMap` persistant et le flux WebGL qu'après avoir survécu comme inlier PnP sur plusieurs trames consécutives.
   - Dans le **Local Bundle Adjustment**, les Keyframes d'ancrage en queue de fenêtre glissante restent figées : cela empêche mathématiquement la contraction/dilatation libre de l'échelle monoculaire pendant l'optimisation non-linéaire.

---

## 4. Arborescence du dépôt

```text
mono3d-vo/
├── ARCHITECTURE.md                  # Spécification architecturale de référence
├── README.md                        # Guide d'utilisation (Webcam PC, WebGL, Calibration, Benchmarks)
├── pyproject.toml                   # Packaging Python & configuration pytest
├── requirements.txt                 # Dépendances épinglées minimales
├── configs/
│   └── default_arm_profile.yaml     # Paramètres calibrés pour le Profil 1 (ARM Cortex-A, 640x480 @ 30 FPS)
├── tools/
│   └── calibrate_camera.py          # Outil de calibration damier (live webcam ou dossier d'images) -> YAML
├── src/
│   └── mono3d/
│       ├── __init__.py
│       ├── contracts.py             # Structures SoA typées & constantes mémoires bornées
│       ├── config.py                # Chargement et validation de la configuration YAML
│       ├── cli.py                   # Point d'entrée CLI (webcam PC, vidéo ou scène synthétique + WebGL)
│       ├── acquisition/
│       │   ├── calibration.py       # Modèle K/D, fallback heuristique auto & undistort sparse
│       │   └── camera_stream.py     # Webcam threadée drop-oldest, lecteur vidéo & scène 3D synthétique
│       ├── frontend/
│       │   ├── grid_detector.py     # Détecteur FAST-9 avec grille d'occupation 8x6 O(1)
│       │   └── klt_tracker.py       # Pyramide partagée + KLT Forward-Backward + gestion des IDs
│       ├── geometry/
│       │   ├── initializer.py       # Bootstrap 2-vues (Matrice Essentielle, chiralité, parallaxe, Z_med=1)
│       │   ├── pose_estimator.py    # Suivi 3D-2D AP3P RANSAC + Motion-only BA (Levenberg-Marquardt)
│       │   ├── triangulator.py      # Triangulation DLT stateless + 4 filtres géométriques
│       │   └── local_ba.py          # Local Bundle Adjustment à Jacobienne creuse (Huber + jauge figée)
│       ├── mapping/
│       │   ├── keyframe_policy.py   # Critères d'insertion et d'élagage (culling) de Keyframes
│       │   └── bounded_map.py       # Pool SoA 2048 pts (probation) + VoxelHashMap LRU fixe (32 768 voxels)
│       ├── pipeline/
│       │   └── vo_engine.py         # Orchestrateur temps réel pur (zéro dépendance IHM)
│       └── viz/
│           ├── snapshot_slot.py     # Pont atomique non-bloquant maxsize=1 (drop-oldest)
│           ├── web_server.py        # Serveur HTTP/JSON asynchrone découplé
│           └── static/
│               └── index.html       # Viewer 3D WebGL temps réel + vue 2D KLT + HUD télémétrie FPS/RAM
├── tests/
│   ├── test_calibration_and_soa.py  # Tests undistort sparse, fallback heuristique et contrats SoA
│   ├── test_geometry_and_ba.py      # Tests exacts bootstrap, PnP, triangulation, filtres et Local BA
│   └── test_pipeline_and_memory.py  # Test E2E reconstruction 3D + preuve de mémoire bornée O(1)
└── benchmarks/
    └── run_benchmark.py             # Benchmark latences p50/p95/p99, FPS, ATE pose et empreinte RAM
```
