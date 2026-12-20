#!/usr/bin/env python3
"""ISPRS: rescore existing predictions only. Run from Project with python isprs_bins.py run.
No training, no torch, no network. Only the fresh results folder and its ZIP are written.
"""

from pathlib import Path
import argparse, hashlib, json, csv, zipfile, datetime as dt, sys, os
from itertools import product, permutations
from collections import defaultdict
from statistics import mean, stdev

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

Z = ("Anambra", "Kogi", "Sokoto", "Borno")
SEEDS = (42, 123, 456, 789, 2024)
DIRECTIONS = list(permutations(Z, 2))
BASE = {
    "Prithvi FT + aux.": "prithvi_finetune_aux",
    "Frozen + aux.": "prithvi_probe_aux",
    "Frozen optical": "prithvi_probe",
    "CNN-LSTM": "cnnlstm",
    "Random forest": "rf",
    "CNN-TAE": "cnntae",
    "XGBoost": "xgb",
    "Static ResNet": "resnet",
}
EXTRA = {"ViT-S": "vit_S", "CNN-S": "cnn_S", "ViT-L random": "vit_L"}
BINS = ("0-1", "1-2", "2-5", "5-10", ">10")
GROUPS = ("full", "<=2", ">2") + BINS
PAIRS = [("CNN-LSTM", "Random forest"), ("Prithvi FT + aux.", "ViT-L random"), ("ViT-S", "CNN-S")]


# Fixed before seeing five-bin results. Contains summary checks and file digests only.
# fmt: off
REF={
 "counts": {
  "Anambra": [
   182,
   2700,
   146
  ],
  "Kogi": [
   300,
   2700,
   177
  ],
  "Sokoto": [
   79,
   1350,
   64
  ],
  "Borno": [
   300,
   2700,
   453
  ]
 },
 "checks": {
  "Prithvi FT + aux.": {
   "Kogi_Anambra": 0.992,
   "Kogi_Sokoto": 0.957,
   "Kogi_Borno": 0.656,
   "Anambra_Kogi": 0.98,
   "Anambra_Sokoto": 0.948,
   "Anambra_Borno": 0.687,
   "Sokoto_Kogi": 0.938,
   "Sokoto_Anambra": 0.937,
   "Sokoto_Borno": 0.851,
   "Borno_Kogi": 0.959,
   "Borno_Anambra": 0.986,
   "Borno_Sokoto": 0.978
  },
  "Frozen + aux.": {
   "Kogi_Anambra": 0.985,
   "Kogi_Sokoto": 0.792,
   "Kogi_Borno": 0.668,
   "Anambra_Kogi": 0.983,
   "Anambra_Sokoto": 0.942,
   "Anambra_Borno": 0.78,
   "Sokoto_Kogi": 0.768,
   "Sokoto_Anambra": 0.685,
   "Sokoto_Borno": 0.819,
   "Borno_Kogi": 0.947,
   "Borno_Anambra": 0.94,
   "Borno_Sokoto": 0.971
  },
  "Frozen optical": {
   "Kogi_Anambra": 0.983,
   "Kogi_Sokoto": 0.829,
   "Kogi_Borno": 0.639,
   "Anambra_Kogi": 0.982,
   "Anambra_Sokoto": 0.942,
   "Anambra_Borno": 0.772,
   "Sokoto_Kogi": 0.76,
   "Sokoto_Anambra": 0.696,
   "Sokoto_Borno": 0.807,
   "Borno_Kogi": 0.946,
   "Borno_Anambra": 0.943,
   "Borno_Sokoto": 0.969
  },
  "CNN-LSTM": {
   "Kogi_Anambra": 0.989,
   "Kogi_Sokoto": 0.801,
   "Kogi_Borno": 0.767,
   "Anambra_Kogi": 0.954,
   "Anambra_Sokoto": 0.528,
   "Anambra_Borno": 0.627,
   "Sokoto_Kogi": 0.926,
   "Sokoto_Anambra": 0.944,
   "Sokoto_Borno": 0.859,
   "Borno_Kogi": 0.951,
   "Borno_Anambra": 0.955,
   "Borno_Sokoto": 0.879
  },
  "Random forest": {
   "Kogi_Anambra": 0.992,
   "Kogi_Sokoto": 0.778,
   "Kogi_Borno": 0.449,
   "Anambra_Kogi": 0.956,
   "Anambra_Sokoto": 0.881,
   "Anambra_Borno": 0.44,
   "Sokoto_Kogi": 0.96,
   "Sokoto_Anambra": 0.919,
   "Sokoto_Borno": 0.726,
   "Borno_Kogi": 0.913,
   "Borno_Anambra": 0.793,
   "Borno_Sokoto": 0.97
  },
  "CNN-TAE": {
   "Kogi_Anambra": 0.989,
   "Kogi_Sokoto": 0.804,
   "Kogi_Borno": 0.536,
   "Anambra_Kogi": 0.951,
   "Anambra_Sokoto": 0.425,
   "Anambra_Borno": 0.478,
   "Sokoto_Kogi": 0.924,
   "Sokoto_Anambra": 0.981,
   "Sokoto_Borno": 0.832,
   "Borno_Kogi": 0.855,
   "Borno_Anambra": 0.66,
   "Borno_Sokoto": 0.952
  },
  "XGBoost": {
   "Kogi_Anambra": 0.994,
   "Kogi_Sokoto": 0.856,
   "Kogi_Borno": 0.434,
   "Anambra_Kogi": 0.938,
   "Anambra_Sokoto": 0.532,
   "Anambra_Borno": 0.517,
   "Sokoto_Kogi": 0.902,
   "Sokoto_Anambra": 0.931,
   "Sokoto_Borno": 0.67,
   "Borno_Kogi": 0.791,
   "Borno_Anambra": 0.691,
   "Borno_Sokoto": 0.97
  },
  "Static ResNet": {
   "Kogi_Anambra": 0.991,
   "Kogi_Sokoto": 0.532,
   "Kogi_Borno": 0.47,
   "Anambra_Kogi": 0.888,
   "Anambra_Sokoto": 0.387,
   "Anambra_Borno": 0.439,
   "Sokoto_Kogi": 0.896,
   "Sokoto_Anambra": 0.958,
   "Sokoto_Borno": 0.81,
   "Borno_Kogi": 0.768,
   "Borno_Anambra": 0.679,
   "Borno_Sokoto": 0.943
  }
 },
 "means": {
  "Prithvi FT + aux.": [
   0.906,
   0.769
  ],
  "Frozen + aux.": [
   0.857,
   0.73
  ],
  "Frozen optical": [
   0.856,
   0.726
  ],
  "CNN-LSTM": [
   0.848,
   0.715
  ],
  "Random forest": [
   0.815,
   0.731
  ],
  "CNN-TAE": [
   0.782,
   0.669
  ],
  "XGBoost": [
   0.769,
   0.691
  ],
  "Static ResNet": [
   0.73,
   0.624
  ]
 },
 "elev": {
  "Anambra": [
   20.2389337728,
   171.6983093503,
   29.569180162
  ],
  "Kogi": [
   41.0081095378,
   181.4626930938,
   70.5263212387
  ],
  "Sokoto": [
   212.7845999802,
   267.8056046332,
   220.628408432
  ],
  "Borno": [
   299.0254385742,
   361.1142163938,
   307.2109902511
  ]
 },
 "hash": {
  "Anambra": [
   "9779214d0db36f19613a84ff1c59b80689885189bd8225275331f976db229691",
   "6b0e815ab3d7d2948a6008e1c8f024b4c66a0b9da589ab01e3ceb96b68356c27"
  ],
  "Kogi": [
   "8a69b1993570c331a4240231721cbe11df88f5d4e3a07d9cd5cda4b49fe04c26",
   "4bf266371855483a6065aa93ae4ab3b405cd6ab203521253012fe9f978734068"
  ],
  "Sokoto": [
   "695bdab53292369d9c52e8e80ea0dea90b7783eb2c9d7cd07f3f417290d565ea",
   "af426af45cd1da222bd4ecb3f1f179cc3bf0e31a11c19057f8805b31cd2cc1d2"
  ],
  "Borno": [
   "8a69b1993570c331a4240231721cbe11df88f5d4e3a07d9cd5cda4b49fe04c26",
   "44f52d3ad8ee382c0eec75b5c931d3aec453c3207eb4b510e0ee3ed4d9358569"
  ]
 },
 "extra": {
  "pt_fixed": {
   "Anambra_Kogi_42": [
    "1e-5",
    "8b43ee84d016b714c81fe58aa4e5a587ccdd28fc10d7c94acbdc8fff29fa779c",
    0.9817876543209876,
    0.8771374764595103
   ],
   "Anambra_Sokoto_42": [
    "1e-5",
    "67b9747c379b45dfe95a61b48cf9e599e12d792b2374e59367b622398a54bad6",
    0.9392311298640412,
    0.6532832278481013
   ],
   "Anambra_Borno_42": [
    "1e-5",
    "efc8553c1465260ba4174a1b6e1259c7a080f6dceddf5927399d84a9a4a2add6",
    0.824804938271605,
    0.6836644591611478
   ],
   "Anambra_Kogi_123": [
    "1e-5",
    "d7e4ce114a70de6aa74f16dd4b0122aba9ec4f9da3541624b0a67b1f1927137f",
    0.9760135802469136,
    0.862015065913371
   ],
   "Anambra_Sokoto_123": [
    "1e-5",
    "2530206d6d656b0a2ed72aba3c3f42712f3dda74dd04e1013d6cfcd8e0b6acbd",
    0.950225035161744,
    0.683049841772152
   ],
   "Anambra_Borno_123": [
    "1e-5",
    "23f7d12c2c83c425879d1246861b7f149e3ab857d350d3b371f144abbdba7d6a",
    0.5249493827160494,
    0.5092494481236203
   ],
   "Anambra_Kogi_456": [
    "1e-5",
    "dc44d5506e0271db8a22a92a3fd98b3a1c50031a5171bd32d016acd041743706",
    0.9842049382716048,
    0.8835781544256119
   ],
   "Anambra_Sokoto_456": [
    "1e-5",
    "3218a81fea2b9b3434392d02b117f86ba0f810ff81ba84bab0d7e3f31542bb2d",
    0.960646976090014,
    0.7494066455696202
   ],
   "Anambra_Borno_456": [
    "1e-5",
    "c33c1f8fc73fdf20243dd69727358a828d5d32d67d58d5f4c2b02dfa6ab9cd01",
    0.6421185185185185,
    0.5625533480500368
   ],
   "Anambra_Kogi_789": [
    "1e-5",
    "1fa3edeb32df846a20c99192d59b63b8774082bb9d229c65e6581f34d4f14da5",
    0.9797512345679013,
    0.8745009416195857
   ],
   "Anambra_Sokoto_789": [
    "1e-5",
    "67bb9ecdcdf1a3673614b557780e50aec7dba6f964b208c82ff016aea1dd4bbd",
    0.924524144397562,
    0.6845332278481013
   ],
   "Anambra_Borno_789": [
    "1e-5",
    "7263ff501c02e2a793546b1d97b962d59f6606ab49faf39c6c1dc0256a4558b6",
    0.7182018518518518,
    0.6291685062545989
   ],
   "Anambra_Kogi_2024": [
    "1e-5",
    "8119cdf04c19df201a22bcdda6ad827f1c1e6f9545c9eb58019c7c942de02a40",
    0.9801845679012344,
    0.8630790960451978
   ],
   "Anambra_Sokoto_2024": [
    "1e-5",
    "82ad9013a16fc0ed667a93d684a9046cc95e260e967eaab9b26e1984e026d645",
    0.963694327238631,
    0.6992681962025317
   ],
   "Anambra_Borno_2024": [
    "1e-5",
    "d8f6bf281f34a7a8ab21c58c21fbe73ee5d7249824d17901658a0dd296e6b1e7",
    0.72625,
    0.6386902133922001
   ],
   "Kogi_Anambra_42": [
    "1e-5",
    "eefd18a7b240cc7092e0b8b66b9c5f2b2851cb8242b7893c640d7afc0741c6b9",
    0.9931725681725682,
    0.9286843293692608
   ],
   "Kogi_Sokoto_42": [
    "1e-5",
    "b0032c555669c6f93592901157876f5369f1486b40200d845b06d00d4f81c389",
    0.9429160806375996,
    0.7675039556962026
   ],
   "Kogi_Borno_42": [
    "1e-5",
    "41c9b625ce95473b4e2bba134592a13dac5c475468df02ca5ef35c4ce05e7f52",
    0.5069691358024692,
    0.4689551140544518
   ],
   "Kogi_Anambra_123": [
    "1e-5",
    "30212e0cdf82c317abbe59df0ab1c578f4746470eb8d51f6f53349be29f4e67d",
    0.9928083028083028,
    0.9338401324702694
   ],
   "Kogi_Sokoto_123": [
    "1e-5",
    "124a17848a0090dcbd315aa40d33ed47c9662e63d786f874fb6f6d81de7c1da7",
    0.9689779653070792,
    0.7653283227848101
   ],
   "Kogi_Borno_123": [
    "1e-5",
    "e72fac493b2d3a63c68981c5cca61c5864eee0ffe3452bdb7b8b7326ed7f8315",
    0.5778882716049383,
    0.5061957321559971
   ],
   "Kogi_Anambra_456": [
    "1e-5",
    "ad48eeb4c0882cdcc285e8d7a20951947c93ba0ec257a323948f1aa9519777b9",
    0.9923707773707774,
    0.9249774198404336
   ],
   "Kogi_Sokoto_456": [
    "1e-5",
    "1c94c637ab61a37aa3482a11a089d14fb3e140f06c65220ad8188bd001a17110",
    0.9674917955930614,
    0.7705696202531646
   ],
   "Kogi_Borno_456": [
    "1e-5",
    "6464be62b355f167f8f749974ee407edbc99a9f2dcef69cb863bedc79dce322b",
    0.7269253086419754,
    0.5974098601913171
   ],
   "Kogi_Anambra_789": [
    "1e-5",
    "dd487a94dbc7a2b5786b7730bdf0b1bfc7128a9f3190b81db18813a358b17ae0",
    0.9922120472120473,
    0.924808068643685
   ],
   "Kogi_Sokoto_789": [
    "1e-5",
    "d5d104dd8c18d1168dfae1dc577f39f83eea8194c5ccd7b93fdecefc3418f189",
    0.9502766057196436,
    0.7468354430379747
   ],
   "Kogi_Borno_789": [
    "1e-5",
    "652344e60a509497997d68e31faf90d2303ec986cc280209daba26a796674a57",
    0.735504938271605,
    0.5869131714495953
   ],
   "Kogi_Anambra_2024": [
    "1e-5",
    "6ae602b5a48c203af29087120a59db8c524eacdc3922e103c08526343a4f6bab",
    0.990791615791616,
    0.9303025741381906
   ],
   "Kogi_Sokoto_2024": [
    "1e-5",
    "30a1fea0642c1ecb92ec48aa9f44df1403a935ba77af43e80c8118276f245c31",
    0.9574402250351618,
    0.7150909810126582
   ],
   "Kogi_Borno_2024": [
    "1e-5",
    "d3e3b80ba7e19acd9d6e88884c6c1b2357d79e58d7db4edfbe47aeab3cf51e9d",
    0.7304364197530864,
    0.6234878587196468
   ],
   "Sokoto_Anambra_42": [
    "1e-5",
    "81eae7ea44a8009df4a3c21020ce52733e8e778142b4cc19627b1a80b2067017",
    0.8953398453398453,
    0.6910469667318982
   ],
   "Sokoto_Kogi_42": [
    "1e-5",
    "c72024b05c7c83df398d1cc1e794eb0e851f1c39eb64dbabb4955bc1d41f8ea1",
    0.9409074074074074,
    0.789105461393597
   ],
   "Sokoto_Borno_42": [
    "1e-5",
    "d6148b6c10ecdc6eeb74f2adef01be28dfb5bc1ebea7889a5747cfa83e640230",
    0.8976160493827159,
    0.7441942604856512
   ],
   "Sokoto_Anambra_123": [
    "1e-5",
    "9f89de932cea80670d42a72e8d55398b2b03ced7129720d37d04185e09b2a8da",
    0.9321336996336996,
    0.7743865723317778
   ],
   "Sokoto_Kogi_123": [
    "1e-5",
    "e2dec267dd98ca944cc5fdcaf988670bf23f9b0d41936aac3f902c91837cd675",
    0.9429314814814816,
    0.767909604519774
   ],
   "Sokoto_Borno_123": [
    "1e-5",
    "de70f9d064e8850a3b11db4fbc333814966db79734e0e262feb6460704852a0d",
    0.841327160493827,
    0.694400294334069
   ],
   "Sokoto_Anambra_456": [
    "1e-5",
    "094de36d381b991e2ee95540c43accf40351cf2d486a878e7cee63180fdfbfa3",
    0.8997232397232396,
    0.5337761553514979
   ],
   "Sokoto_Kogi_456": [
    "1e-5",
    "054b521187b4c364284033fa43fbb37f2edf765d154833c80af1ffbeec816e89",
    0.91355987654321,
    0.7058662900188325
   ],
   "Sokoto_Borno_456": [
    "1e-5",
    "cf511a2c167e526987f91f60c22e3214abc7b03597c00e6e60279c6cde3f8674",
    0.7851851851851852,
    0.6980426784400293
   ],
   "Sokoto_Anambra_789": [
    "1e-5",
    "310ccb7dc04cfd3147ba53eebe58e496447bd26cce655f49a858404e3585f835",
    0.9859656084656084,
    0.8756209543880777
   ],
   "Sokoto_Kogi_789": [
    "1e-5",
    "64d58f99d4b14969bc7cc40416052208a3593055d5886af2fea5086fe180ecd9",
    0.9595456790123458,
    0.8415065913370998
   ],
   "Sokoto_Borno_789": [
    "1e-5",
    "232b7b341e6f2f3294c96e0a57bdfd18fb37f6006ba3a42a827278e69391acd4",
    0.8684679012345679,
    0.7266593083149375
   ],
   "Sokoto_Anambra_2024": [
    "1e-5",
    "fd9eb2100cdbeed7fe9dc75d24f01454184842f9218ee7631c4d382db891a5d4",
    0.9735673585673584,
    0.8633147674243564
   ],
   "Sokoto_Kogi_2024": [
    "1e-5",
    "fc01f9b058d3c26900f86dc13f93c4c3617f87fa1718bf037d8ff5110300be33",
    0.932204938271605,
    0.8114124293785312
   ],
   "Sokoto_Borno_2024": [
    "1e-5",
    "fe6ed194f0ddd70687c6f48b36ed16eb01d2b9b0fe80bee1d77973fc80ae2836",
    0.8627765432098766,
    0.7253789551140544
   ],
   "Borno_Anambra_42": [
    "1e-5",
    "e4f05e20edc9c38847995fce4aa830d01a9064a97dac8485538e0ef9e4e30497",
    0.9880718355718356,
    0.8934780972452205
   ],
   "Borno_Kogi_42": [
    "1e-5",
    "a929d27b201dcee015f00bf22e240ae9886804f664254fe055cc529d8e0bd2c0",
    0.969241975308642,
    0.907909604519774
   ],
   "Borno_Sokoto_42": [
    "1e-5",
    "0b2baff80df906089e5e2230b63385fb4de531aaed37fc953a079ad324cf78fd",
    0.9792592592592592,
    0.8188291139240507
   ],
   "Borno_Anambra_123": [
    "1e-5",
    "fed02862e6e201706adf30828a148e21a358b24b081e2b4f32fd490c1da9ca40",
    0.9884147334147336,
    0.8934592804455819
   ],
   "Borno_Kogi_123": [
    "1e-5",
    "23dc4cece33a4cda4e360ae22a82f2922c4cf879caad7760c26ac27983a033a0",
    0.9332981481481482,
    0.8666949152542371
   ],
   "Borno_Sokoto_123": [
    "1e-5",
    "e36eadaef81651429ce720af591b5d695879f1f4046e48bc8ac6790e6e312224",
    0.9776371308016876,
    0.8051819620253164
   ],
   "Borno_Anambra_456": [
    "1e-5",
    "cb4f3d51753703364705c203c93a6f9ae55213ad4734fabf5f2232428d7efd02",
    0.9723616198616198,
    0.7703221436098149
   ],
   "Borno_Kogi_456": [
    "1e-5",
    "1ee677b7b4315124fa8b43c555930d735b0874260c0e6ee6a706a664c5873e4e",
    0.9530111111111113,
    0.8627871939736346
   ],
   "Borno_Sokoto_456": [
    "1e-5",
    "5bbcd32935721687a1dd54fe256d86cf14c8bc32c7020bdd736ba8bef859135a",
    0.9801593999062354,
    0.8289161392405063
   ],
   "Borno_Anambra_789": [
    "1e-5",
    "27d37e9e22cd41426acea260da27cf51294e6556faaeb912470de32d1d7874cd",
    0.9914387464387464,
    0.9090019569471623
   ],
   "Borno_Kogi_789": [
    "1e-5",
    "96fbc58f80558fc42dcf8991d415fc2ed9d7b4e7a5aa7a0509a64217f272f251",
    0.9665765432098766,
    0.8943126177024481
   ],
   "Borno_Sokoto_789": [
    "1e-5",
    "9202d62ecd140bf6dc5423e9a065677ec9ced1b4e913b04efd9afc9c8c858209",
    0.9731833098921706,
    0.7814477848101266
   ],
   "Borno_Anambra_2024": [
    "1e-5",
    "942cb64b3f6c00a35d35a95e60f8fabf6800964932e318d11b8bbfb342951455",
    0.988966218966219,
    0.8983892819509257
   ],
   "Borno_Kogi_2024": [
    "1e-5",
    "05055bac2137f3b637f22ae97677707be8edfa34aa4a4293bd92d9aadb6ece68",
    0.9713506172839508,
    0.8899811676082863
   ],
   "Borno_Sokoto_2024": [
    "1e-5",
    "74652be26dec928284d1cd3a7460a9c84c67ef2f016ee0288927e41709285e7b",
    0.9816971401781528,
    0.8277294303797468
   ]
  },
  "cnn_S": {
   "Anambra_Borno_42": [
    "1e-4",
    "d85a703caa3d565baa71eac2740d2781cbb7fb118d8ad69c366b7330db2475f6",
    0.8747179012345679,
    0.7146504782928623
   ],
   "Anambra_Borno_123": [
    "1e-4",
    "abaf9bd3718f7611f3fe04365bf407d955eb4a012afa8927a2ba017afc0d3a92",
    0.8833462962962964,
    0.7191648270787344
   ],
   "Anambra_Borno_456": [
    "1e-4",
    "b99a1ff4b40e52f98053c0c86a24eb020234fb7c0f1c711fc6a6d98de83dd389",
    0.8609148148148148,
    0.7055629139072849
   ],
   "Anambra_Borno_789": [
    "1e-4",
    "ac57cfd4b8aaad274c87973c17473d2d06b75529d71e2603d3b1251e54259638",
    0.8892617283950617,
    0.7284473877851362
   ],
   "Anambra_Borno_2024": [
    "1e-4",
    "955824814165126e0f4afc7c42210b8f3d40f3393fe54c34d25ad7effa537702",
    0.876645061728395,
    0.7121449595290655
   ],
   "Anambra_Kogi_42": [
    "1e-4",
    "ce158b796d81bd9dad052fb002ffe31c992f34f217d9550ef6aa399f2a5c0aea",
    0.9453635802469136,
    0.7843973634651602
   ],
   "Anambra_Kogi_123": [
    "1e-4",
    "3462024ccc38614c182c4b68880717293936ed38e2e123e1a915bacb5fc850c2",
    0.9398148148148148,
    0.7670621468926554
   ],
   "Anambra_Kogi_456": [
    "1e-4",
    "dff31565ed984e96d2bc1b8220741464d0698ce2b2474c6c74b19e1eae0d1f2d",
    0.9379895061728396,
    0.7953389830508475
   ],
   "Anambra_Kogi_789": [
    "1e-4",
    "d51b2b456c0904b44b5095a66311c65f224d9289713dfe7d07212d720a237eba",
    0.9519975308641976,
    0.8106403013182674
   ],
   "Anambra_Kogi_2024": [
    "1e-4",
    "43c00ff3af21c432d9a2f2bb3ddaa2f17fc469c297eb7e7f5470df8502e614af",
    0.9576308641975309,
    0.8366290018832392
   ],
   "Anambra_Sokoto_42": [
    "1e-4",
    "4768dfa20aeb56e7b8ced23dbe42e863da62e8a99234cb9ea8640dbd22ca4eb8",
    0.7081434599156118,
    0.6519976265822784
   ],
   "Anambra_Sokoto_123": [
    "1e-4",
    "956d4ca2f0bb389fcde4d65ebb3ea6fdf6e943d797ceb50d358963abc90db009",
    0.7060571964369433,
    0.668117088607595
   ],
   "Anambra_Sokoto_456": [
    "1e-4",
    "290f719a8f3f99f858e1c7b4b3eaf2b11177bc012cc6813522a5cc18a7cdf950",
    0.6706094702297234,
    0.6461629746835442
   ],
   "Anambra_Sokoto_789": [
    "1e-4",
    "061374d8adbdf9d888775c9247b01b21fbef72d8f17a480acd824221481486a3",
    0.7605344585091421,
    0.7126186708860759
   ],
   "Anambra_Sokoto_2024": [
    "1e-4",
    "a91175910989bc0fc585baea50b47f1a10e835ac31512796207a8f9df28464fa",
    0.7511767463666198,
    0.7134098101265822
   ],
   "Borno_Anambra_42": [
    "1e-4",
    "d4fa802f58cc03be9165ed8d6b66d8711db127aa1eaaf125a8e7224dde76c7ff",
    0.933001628001628,
    0.8225575794068946
   ],
   "Borno_Anambra_123": [
    "1e-4",
    "7425904796bcdb22e51771fc9a5c266b0b55ef66ed83feb4ffc39b167358ea3a",
    0.9542429792429792,
    0.8465301821466205
   ],
   "Borno_Anambra_456": [
    "1e-4",
    "dfa46f6282f6cbc355bbae6c59cd42a40eb9713ab60cc2ad8590225a90b825d4",
    0.9491554741554742,
    0.8315896432334788
   ],
   "Borno_Anambra_789": [
    "1e-4",
    "c07409d2f0e5c7bb9578c5d27f13ae1c19f8b612c825cabc5861c2fd2361224f",
    0.9355189255189256,
    0.8032891765768477
   ],
   "Borno_Anambra_2024": [
    "1e-4",
    "051f637d1b991824a013c3f5333bee1024dcf11c12ba78120b800a0d2e40c5eb",
    0.8778408628408627,
    0.6962215866325456
   ],
   "Borno_Kogi_42": [
    "1e-4",
    "2be341b65984d3c6ce3da8b02ceba773f5b157c4e3b4f4608ab648e01e2ef0f6",
    0.8213530864197531,
    0.8149905838041431
   ],
   "Borno_Kogi_123": [
    "1e-4",
    "0b9915c11062539eb75449d1df26108e27237d59422cd8bb4f6224a8a5007b87",
    0.7657111111111111,
    0.8015254237288136
   ],
   "Borno_Kogi_456": [
    "1e-4",
    "410195e8b0a19049b5378d401b23ad3e4b4b29658e2dc5e0a40f7adb6d68d264",
    0.8386679012345679,
    0.8333898305084746
   ],
   "Borno_Kogi_789": [
    "1e-4",
    "ae029a48509c39efc728508139aa2287a9fee7b8fe6678d2088074544afdec49",
    0.7725271604938271,
    0.7860075329566855
   ],
   "Borno_Kogi_2024": [
    "1e-4",
    "d41b5b0d4a7b28f72cc16fe3192777e1610c3eb8ab5b326f6b2e73e1796764f9",
    0.716629012345679,
    0.7476459510357816
   ],
   "Borno_Sokoto_42": [
    "1e-4",
    "297a6ae8800c56244c3172c7f22328f7e71c2fe4ca493907a9880722e88d5f39",
    0.954074074074074,
    0.8172468354430379
   ],
   "Borno_Sokoto_123": [
    "1e-4",
    "730df3bb62508c7dece052f20637644f654ea35d0ce4f95cac70da1911ce995f",
    0.94530707923113,
    0.7919303797468356
   ],
   "Borno_Sokoto_456": [
    "1e-4",
    "260ec878a15a181cd803876f8e687f38ce5fd66f6cf74259a385c813dd804050",
    0.950182841068917,
    0.7933148734177216
   ],
   "Borno_Sokoto_789": [
    "1e-4",
    "b48e690a1a28d180fa209ebf92fe37b0da8c1779305c29446e2d6453cfe11f92",
    0.9181622128457572,
    0.8180379746835442
   ],
   "Borno_Sokoto_2024": [
    "1e-4",
    "50ffd06b9221a69eb9b34a2a24c318e00f0d6968277144069435a7cd9af61099",
    0.9399624941397092,
    0.7794699367088607
   ],
   "Kogi_Anambra_42": [
    "1e-4",
    "db65c9c7f385956acc87ab2c030378b417acc4da92f12a1d9d92ccca17ddc276",
    0.9881786731786733,
    0.9319584525063976
   ],
   "Kogi_Anambra_123": [
    "1e-4",
    "b2a88dee3d1a63a4ab8109d3dbceb66c0d88f1a77dcee2d2b0c4b6349c8b9add",
    0.988596866096866,
    0.9029241306638568
   ],
   "Kogi_Anambra_456": [
    "1e-4",
    "ffa7341464d9e917b74ff6e83aa9dded60291ad9cea922105730bab22d848b5f",
    0.9899623524623524,
    0.9223995182899292
   ],
   "Kogi_Anambra_789": [
    "1e-4",
    "d5629253ab13189a623fbd83c5874ad2e47c7fa0e3462d92ea7899412013276b",
    0.9892572242572244,
    0.9217032967032966
   ],
   "Kogi_Anambra_2024": [
    "1e-4",
    "3cacc4438be00ef771b5af7979b6f99aefc4960e535259a3070ba3a562744340",
    0.9866198616198616,
    0.9122572632846608
   ],
   "Kogi_Borno_42": [
    "1e-4",
    "578df7db857ce6dfb18090f17d70d96e1c0d3baf3c3cb3f71560977c69b4e3e5",
    0.8582388888888888,
    0.7028550404709346
   ],
   "Kogi_Borno_123": [
    "1e-4",
    "7754166270fc4ec702e5c114286fbf021d2da4fd2e028fdcf0d5072400803fce",
    0.8319086419753086,
    0.6863723325974981
   ],
   "Kogi_Borno_456": [
    "1e-4",
    "0dae73a0942115c0a236149b5ed2fe652b912962469e0a83e77812807ca81b50",
    0.7438493827160494,
    0.6384657836644592
   ],
   "Kogi_Borno_789": [
    "1e-4",
    "2a6b30bd2a8327f843d747c55bb0c4e3cd35c646be20d9816b3f9aa636b6cfc5",
    0.8389759259259258,
    0.6893414275202355
   ],
   "Kogi_Borno_2024": [
    "1e-4",
    "9029d2f60a7b0658167ab2214ed7c45b2524015123cadf2e2c4bfd4e2db819c2",
    0.8318413580246912,
    0.6931677704194261
   ],
   "Kogi_Sokoto_42": [
    "1e-4",
    "84458041514350c168092a26b154e49a4be7296b96cd674b7391728bebf514b0",
    0.8404266291608063,
    0.7351661392405063
   ],
   "Kogi_Sokoto_123": [
    "1e-4",
    "e162b662d3e1c541e18dd0aea3cacb5519248d2c610c44d3d52d32953715b28c",
    0.7753305203938115,
    0.7304193037974683
   ],
   "Kogi_Sokoto_456": [
    "1e-4",
    "70769781b22e48d06d576ea29b0f5156f2ca1bc7d1cadd001aa9fd2b9f2bd936",
    0.7414017815283638,
    0.7208267405063291
   ],
   "Kogi_Sokoto_789": [
    "1e-4",
    "295c0282055e8fe792c5249ad14baa5a6b84877f3323dfb4846b6f27206fd34e",
    0.7814533520862634,
    0.7184533227848101
   ],
   "Kogi_Sokoto_2024": [
    "1e-4",
    "d71451b03f3e5ab2839ecfd7349cb6a066ddc044fae47f861d050015fe26c4d2",
    0.7943037974683544,
    0.7658227848101267
   ],
   "Sokoto_Anambra_42": [
    "1e-5",
    "6098f11d702862ccbb03bc0d2bbc9e2ef734008235cd8d78e2f317ba1a6adbcc",
    0.9810490435490437,
    0.869881830498269
   ],
   "Sokoto_Anambra_123": [
    "1e-5",
    "ba41b618e9c371c3ed6a0a3df4ea842625c6c2a1db956748ffb1950c19aec1ad",
    0.9805636955636956,
    0.8590245371067289
   ],
   "Sokoto_Anambra_456": [
    "1e-5",
    "6fc213781e0ce4d5d5f0e9f8a0c5aba38f23368becff756cec468194867edd14",
    0.9495868945868946,
    0.7827035977720909
   ],
   "Sokoto_Anambra_789": [
    "1e-5",
    "9b503c2bad01d9f2f796469984b6f0148e5c1c384e1295b352e95801f11a9d33",
    0.9639387464387464,
    0.7837197049525817
   ],
   "Sokoto_Anambra_2024": [
    "1e-5",
    "97e713447d88508d349fd827bcf7498b66466c3a652d8769c3fe2fab9df79f2a",
    0.9752452177452176,
    0.8308369712479301
   ],
   "Sokoto_Borno_42": [
    "1e-5",
    "1f0f2660ffa4f5fcabc5d65a8227cb38083e929862a51475003fd95836a5ddd9",
    0.9095333333333334,
    0.7393083149374541
   ],
   "Sokoto_Borno_123": [
    "1e-5",
    "473e2dac6507f5faae08a9fcf091b136fc26e48d1bb1132e39f262b9084d26de",
    0.8860481481481483,
    0.7250699043414275
   ],
   "Sokoto_Borno_456": [
    "1e-5",
    "ba298e527220484ec93c2f4dd0ba323a4854754d91992882bcddbc5467da57dc",
    0.9063049382716049,
    0.7403679175864606
   ],
   "Sokoto_Borno_789": [
    "1e-5",
    "b4b682210c3aa254e574abffc82fa9fdb7f6ca0a3e655c7600634f40ced0983b",
    0.862093827160494,
    0.7199632082413541
   ],
   "Sokoto_Borno_2024": [
    "1e-5",
    "beda72d8f67ff241b0693bf203cf7d7d6880b10b400d4e3beb5eaee0ce1b58c9",
    0.8921629629629629,
    0.7358572479764532
   ],
   "Sokoto_Kogi_42": [
    "1e-5",
    "5f6f22b7cfcf0f0e8c972aa50b274d70db6b51cd7e8be190477400272f3b74b0",
    0.9000641975308642,
    0.7920715630885123
   ],
   "Sokoto_Kogi_123": [
    "1e-5",
    "971f069fc9eed8e479ccc93693185d0d14aee8dc4d40efdeae1a175d2c667d34",
    0.8900123456790123,
    0.7826553672316384
   ],
   "Sokoto_Kogi_456": [
    "1e-5",
    "2847eac3ff7a89de0ac69af0b254eeb9a33f641cd428a77ef2309a6275027ed8",
    0.8227148148148148,
    0.7834839924670434
   ],
   "Sokoto_Kogi_789": [
    "1e-5",
    "7092499d17595114eab6410a8995e2dc82d15f9cb90379ea4dc14728f9b0ca61",
    0.8781320987654321,
    0.78045197740113
   ],
   "Sokoto_Kogi_2024": [
    "1e-5",
    "a80a0db4c5fc671062f3b6bb7e023764f92490563e06a3712c8268288b4eeeb5",
    0.8849037037037037,
    0.7863276836158193
   ]
  },
  "vit_L": {
   "Anambra_Borno_42": [
    "1e-5",
    "009f02051f13d9a11ec67c57f7318a72f9f1cde56b6e75f63c940dd5ed7e4944",
    0.8903604938271605,
    0.7023436350257543
   ],
   "Anambra_Borno_123": [
    "1e-5",
    "15fb5b4bcf159ba6ca2b7c4394e12894887bf2fdbc3569dde4afbe44162a540a",
    0.8930629629629631,
    0.7483664459161148
   ],
   "Anambra_Borno_456": [
    "1e-5",
    "b11c309a10045aa8a89a04b3c1ba6087a8b778517724733086f3b3942f7f7c8b",
    0.8504135802469136,
    0.7054341427520237
   ],
   "Anambra_Borno_789": [
    "1e-5",
    "f96651cc16005a71a985b9d549b3869920266c6c74f0f3eb4037f209f43c2ab9",
    0.8468654320987654,
    0.7079948491537895
   ],
   "Anambra_Borno_2024": [
    "1e-5",
    "cfb3a1c339e237194d6b9e7745ff7d33503dd8d6cd388088702e574302b163fa",
    0.8559925925925926,
    0.6501508462104489
   ],
   "Anambra_Kogi_42": [
    "1e-5",
    "2f382aca2b70226f6ddcd04f0e8ec1f39a096c8ab071b0171dba1fdd618f325b",
    0.9697876543209876,
    0.8176271186440678
   ],
   "Anambra_Kogi_123": [
    "1e-5",
    "f27dd0d1bd9206c32cc8b3e5e81c60ea4fe46ba66681a944a37cf00e725b6e0d",
    0.96969012345679,
    0.8650094161958568
   ],
   "Anambra_Kogi_456": [
    "1e-5",
    "ddfe31e39c7193d883d20c30ce7b9981fe9fdd6f62ee29528fec7c94c3db7ab5",
    0.9790716049382716,
    0.8627683615819209
   ],
   "Anambra_Kogi_789": [
    "1e-5",
    "edb30beb3aef26e3c93f52400bd4f06e71a47662736ddfa59bba3d64001ae73c",
    0.9757648148148148,
    0.8509133709981169
   ],
   "Anambra_Kogi_2024": [
    "1e-5",
    "1ed45e19b3d5cecaf4418128afe7b34fdde991f3f37e65e7c1419c68e342b47e",
    0.9726024691358024,
    0.8457250470809794
   ],
   "Anambra_Sokoto_42": [
    "1e-5",
    "4448989dd1a7faf85f491a4666aebc048ff58f88201e462191df7bf42aaf6f8e",
    0.8543366150961087,
    0.7351661392405063
   ],
   "Anambra_Sokoto_123": [
    "1e-5",
    "4dd342185b08cd0892bd66f03673992a807a21ccebcceaad4ac87500775fd86f",
    0.8188748241912798,
    0.7598892405063291
   ],
   "Anambra_Sokoto_456": [
    "1e-5",
    "91e1a6f8e76e7b228aff5d0b4cdf03443c40d7b0f8f38efbef35c38b98cb118c",
    0.7221378340365683,
    0.6904667721518988
   ],
   "Anambra_Sokoto_789": [
    "1e-5",
    "96f50d1f757ef6d6a2d95f3e6795cfdab2facaf7cb130e9fe7b92f20f5b113f3",
    0.7023816221284576,
    0.6546677215189873
   ],
   "Anambra_Sokoto_2024": [
    "1e-5",
    "2edcf9336f3fa00a0835f3bbdd8b78a905c64cf9e5b76065f280e77f981b7a53",
    0.8508063759962493,
    0.7514833860759493
   ],
   "Borno_Anambra_42": [
    "1e-4",
    "637b7647a8844e0bd12edd2ac79d7ec69e5092d5883b6bbf4587593038e9bd84",
    0.9787240537240538,
    0.8794219479150986
   ],
   "Borno_Anambra_123": [
    "1e-4",
    "efe9321be7b947260bcc340443801f5222b58228e010185034d4dfb78d646ff5",
    0.9756450956450956,
    0.9143835616438356
   ],
   "Borno_Anambra_456": [
    "1e-4",
    "1764e6fa4f2043e2937e0c47d92030ac04978ee865db1918cf6b00fb82b29b1f",
    0.9810175010175012,
    0.9216468463043804
   ],
   "Borno_Anambra_789": [
    "1e-4",
    "0c5e23cdebf54334c60577d9af28dafa8bc2fb21f4e8382e2d6c67b970dfd01a",
    0.968862433862434,
    0.8999698931205781
   ],
   "Borno_Anambra_2024": [
    "1e-4",
    "018856904ae9eb7f39ce5f4b199ef24fce6afb271d97bd873f871fefbad9f532",
    0.9264611314611316,
    0.753725726328466
   ],
   "Borno_Kogi_42": [
    "1e-4",
    "848b11ea906f03c275e7887e3d872991d8878358260da60c4a728b69cbf8704f",
    0.9029555555555556,
    0.8390583804143126
   ],
   "Borno_Kogi_123": [
    "1e-4",
    "dd7191bf4fdac2d96fdf53178643987b677bcf4843ae3a8a39544bfe089ef6ec",
    0.8206185185185185,
    0.8065913370998117
   ],
   "Borno_Kogi_456": [
    "1e-4",
    "22956760ec7cb5823e3b8427924f192478c749628dba16d16c4e12dd34b3252f",
    0.8631197530864196,
    0.8265913370998117
   ],
   "Borno_Kogi_789": [
    "1e-4",
    "71733534c805133470942289db9be7c41fbdd269cc0e7c1e6829c405727f2cdf",
    0.8547246913580248,
    0.8277589453860641
   ],
   "Borno_Kogi_2024": [
    "1e-4",
    "b3562aaae94a70bb66768f43183d4e157fb580ae688e811657a03f92aa2a888b",
    0.7895666666666667,
    0.7463276836158192
   ],
   "Borno_Sokoto_42": [
    "1e-4",
    "3dc68b416ada6e7477a0f5d766bfa76115bade4a7f4838269772f1e80a473800",
    0.9704828879512424,
    0.7869857594936709
   ],
   "Borno_Sokoto_123": [
    "1e-4",
    "0290a546471b38dcd9e2a407fc3f1ecc58cf03d8004a57529da7e33558563150",
    0.9635067979371776,
    0.7632515822784809
   ],
   "Borno_Sokoto_456": [
    "1e-4",
    "e58d9469ca3e97cb02884696bbd86cf3b3575a8bbb110dbcee5348fde7c20951",
    0.968316924519456,
    0.7925237341772152
   ],
   "Borno_Sokoto_789": [
    "1e-4",
    "102cd164251b0a12156be896a77830c04eae756aaf48e888951000032ad3585f",
    0.9687951242381624,
    0.7867879746835443
   ],
   "Borno_Sokoto_2024": [
    "1e-4",
    "6acab2e4e88b1b8f23efc90193fb6c3faeb18890ebf46c7089daf5db24d652b6",
    0.9660478199718704,
    0.7543512658227849
   ],
   "Kogi_Anambra_42": [
    "1e-5",
    "2193fe2eb6dbf8dcabbe02c3beb29c8403cd9fc178f54b7ab22214bad90a3614",
    0.9909147334147334,
    0.9075154297757038
   ],
   "Kogi_Anambra_123": [
    "1e-5",
    "4e320d86f9ddd3619b97f033eaeba17c97c4fff3ff0bda6257a765f18893822d",
    0.9914102564102564,
    0.9130663856691252
   ],
   "Kogi_Anambra_456": [
    "1e-5",
    "a52ed01f2542706016141583a5d706c4bf7ae6c180d0e8447d434ea08ab84440",
    0.9931949531949532,
    0.9351573084449796
   ],
   "Kogi_Anambra_789": [
    "1e-5",
    "c57aac82a8e6125bb5622382a54f8499973118fc191ea50e5f57bc9f3fd6d507",
    0.991929181929182,
    0.9278940237844348
   ],
   "Kogi_Anambra_2024": [
    "1e-5",
    "dc4694106c8effee2623eba207634965b4c08aa78819ca12e91a9537a7b9f86a",
    0.9897283272283272,
    0.9130663856691256
   ],
   "Kogi_Borno_42": [
    "1e-5",
    "de373148d61ea618c7ca2ac0a2b3506a661951f0f533d1170a975d17d2b65a47",
    0.3369123456790123,
    0.4292494481236203
   ],
   "Kogi_Borno_123": [
    "1e-5",
    "72366d80e728a94379b5252db2853a23d579196f6ed0949161b882ffb09b0abc",
    0.5229209876543209,
    0.5465342163355409
   ],
   "Kogi_Borno_456": [
    "1e-5",
    "31a15391f8c14b845ea9e6893cfb010ef1611ec9be66e6edc9bab52768542530",
    0.7194,
    0.6509860191317145
   ],
   "Kogi_Borno_789": [
    "1e-5",
    "17a779747182100e5e4a40e976ba30b96a4941fd23ee9e490e573d208c6b3d55",
    0.6682006172839507,
    0.6345069904341427
   ],
   "Kogi_Borno_2024": [
    "1e-5",
    "719aa3e32848c88bd077363ff1a5bec0efd95fda60a6006a20d37ecc235d569f",
    0.5583037037037037,
    0.5859308314937455
   ],
   "Kogi_Sokoto_42": [
    "1e-5",
    "01b8c6e8c988ea07597cc0715f4555e9ea73ee540f04e0eeb64831efd556813d",
    0.677374589779653,
    0.6307357594936709
   ],
   "Kogi_Sokoto_123": [
    "1e-5",
    "c590acbb41533376870dbc76533dd1d1dbd020f7889ce305ae50e857eb76242f",
    0.7513127051101736,
    0.6862143987341772
   ],
   "Kogi_Sokoto_456": [
    "1e-5",
    "e3d03a3d4b5aac00cf1ccbb319bc885725f7ecd3ddd4e0303d1c54b22775334b",
    0.6898546647913737,
    0.6447784810126583
   ],
   "Kogi_Sokoto_789": [
    "1e-5",
    "c43c97ea80191616f23cabf9942fd644bec061f4ad84d55f6681cb1e4c9b18e5",
    0.8323206751054852,
    0.7323971518987342
   ],
   "Kogi_Sokoto_2024": [
    "1e-5",
    "a58f11f384ceb5489488ccca33226406eab195427647ed7e73e84445902ded1b",
    0.7656868260665729,
    0.6950158227848102
   ],
   "Sokoto_Anambra_42": [
    "1e-4",
    "852c975051c76d0c066526162945e71095cd9d79c4c8bee99601201feb04211d",
    0.9427370777370776,
    0.7546289327111245
   ],
   "Sokoto_Anambra_123": [
    "1e-4",
    "708801a5dd621ee672d6f5ca816b9d3778eaf6046ba45dab09e00caff0ccbb54",
    0.8814285714285713,
    0.6404862261026645
   ],
   "Sokoto_Anambra_456": [
    "1e-4",
    "27443019c313de686889e54c7ece2edc0a247eae7d0de22a9a2e0f3945cea6ff",
    0.9481359381359382,
    0.7287558332078881
   ],
   "Sokoto_Anambra_789": [
    "1e-4",
    "1de2aa9767a66bf63c116208c7614613e338839da84f5f544032705424972df2",
    0.9762596662596662,
    0.8608309498720458
   ],
   "Sokoto_Anambra_2024": [
    "1e-4",
    "082d1adbc524b0e020e6f89e72adde67ead22e23cc4f27e2b7d8f6a6e06c7db8",
    0.9377146927146928,
    0.7548359175071504
   ],
   "Sokoto_Borno_42": [
    "1e-4",
    "346dc280ba7c3b54a3ea24c94a941257a732ede9d6876315aaf873ecc5c74006",
    0.8772537037037037,
    0.7044444444444444
   ],
   "Sokoto_Borno_123": [
    "1e-4",
    "028a9f56d123506fdce524d5a3318e40635cffdc9e1f60e62561036310f6c1c6",
    0.8663913580246914,
    0.6939955849889625
   ],
   "Sokoto_Borno_456": [
    "1e-4",
    "4d6f00d65a120b5d94c57c24e1ec158c2bd7e1bf752d245402cfde0491c78217",
    0.8914277777777777,
    0.7076379690949226
   ],
   "Sokoto_Borno_789": [
    "1e-4",
    "b112e367b1a2891aeb9389dda87edf8bfeef83c61c6b0b34a999836a936fadd3",
    0.8839703703703704,
    0.6976453274466519
   ],
   "Sokoto_Borno_2024": [
    "1e-4",
    "ca67223f74e3dd18ae7b36635f9b59d2fb22ed594137237b25826548faf17c51",
    0.875553086419753,
    0.6890912435614422
   ],
   "Sokoto_Kogi_42": [
    "1e-4",
    "e46d33d326b45416ed43cc93e52b6ba665fe05e82e4c7b4b4fe76cc8bd302db0",
    0.929729012345679,
    0.8147457627118644
   ],
   "Sokoto_Kogi_123": [
    "1e-4",
    "0445a294ff0c9df618cfed33a0141ff5b03e4223d0c5da5617e32312724bcbe8",
    0.8704,
    0.798964218455744
   ],
   "Sokoto_Kogi_456": [
    "1e-4",
    "585cb1f05861243aacd9bde58759bbc33e708669affec8049c61b74cae07d76b",
    0.9549944444444444,
    0.8674576271186442
   ],
   "Sokoto_Kogi_789": [
    "1e-4",
    "2e47f09d8e882d83ec3c672af2b5222509e1f96a9654cec7de069bdccecdcb26",
    0.9722549382716048,
    0.8805367231638418
   ],
   "Sokoto_Kogi_2024": [
    "1e-4",
    "c34561b963092180a8579c5170b30ae4b37510ffe5f1faf06659f617a0ddc60a",
    0.9253962962962964,
    0.7550376647834276
   ]
  },
  "vit_S": {
   "Anambra_Borno_42": [
    "1e-5",
    "9a33a99d02ee5bbc429204b171a5cbb18a6a3a0a2799e6337915e340201464fe",
    0.8978320987654321,
    0.7388520971302429
   ],
   "Anambra_Borno_123": [
    "1e-5",
    "63c1600fe179d674e028d424b230ae795ead745f0a8eb09fe811edb1d473c124",
    0.8536222222222222,
    0.7340029433406916
   ],
   "Anambra_Borno_456": [
    "1e-5",
    "fc4c581e24c07c051610904f5592ffcae952f5f697d6cdd7852777916536ed16",
    0.8992506172839508,
    0.7280463576158942
   ],
   "Anambra_Borno_789": [
    "1e-5",
    "d5168c62af2ae787446f20e8ae1925d39d05877c5ed5556e42853a5903b07b72",
    0.9045432098765432,
    0.7309050772626932
   ],
   "Anambra_Borno_2024": [
    "1e-5",
    "7ab70e0256be2dcaed87ac627f6cbc597aaee7c34bb04ad7cafc2a1c0dbd9ccd",
    0.9062876543209876,
    0.7568653421633554
   ],
   "Anambra_Kogi_42": [
    "1e-5",
    "f989deefbb0859384876cb4ba304b6c60efa23152e7a520970a202aedc1a29c9",
    0.9780530864197532,
    0.8475612052730697
   ],
   "Anambra_Kogi_123": [
    "1e-5",
    "e6e2e89cf552accd2ed30b0598e86b052c3d1a89191e5bdaa4c0866c48065990",
    0.9768592592592592,
    0.8533898305084746
   ],
   "Anambra_Kogi_456": [
    "1e-5",
    "8eb6d09054218fef499d10c3189652a3ca5cb85c1711ba3d1bc8b93aba28a9c6",
    0.9746067901234567,
    0.8387476459510359
   ],
   "Anambra_Kogi_789": [
    "1e-5",
    "efb7e83bd9fc06c8dbbc5029b2e237b1ec76b1dc6db5f35976336785dd625f22",
    0.973925925925926,
    0.8450659133709981
   ],
   "Anambra_Kogi_2024": [
    "1e-5",
    "ce194f9628af9b0b10bb1f0bc2b6327fb163f6e78c2f37a9fca6dd90c0fa6fd4",
    0.9750629629629628,
    0.83939736346516
   ],
   "Anambra_Sokoto_42": [
    "1e-5",
    "3951c600c7be000620aa2f4432fa946a187fe075737e8c56bb2e59948160156d",
    0.8303703703703703,
    0.7607792721518988
   ],
   "Anambra_Sokoto_123": [
    "1e-5",
    "0d36ce2d9ef54ce31f0ac02f197587f5333965588d916625c6a184e51664aa02",
    0.7736708860759495,
    0.698378164556962
   ],
   "Anambra_Sokoto_456": [
    "1e-5",
    "3afadb20d2e856de827dc1d7205f20528dfb0eb9f500c89a856ca87917288181",
    0.8860009376465072,
    0.7912381329113924
   ],
   "Anambra_Sokoto_789": [
    "1e-5",
    "27e0d5d8c64c9796575fca0136379c9694581687508f85e23e598fd9da4c5001",
    0.9042006563525552,
    0.790743670886076
   ],
   "Anambra_Sokoto_2024": [
    "1e-5",
    "0c8a37aaa7f8bb7b04db831c18a0ce449e19f44e5e5b013dd9e93902bcf5e5fa",
    0.8259634317862167,
    0.7654272151898734
   ],
   "Borno_Anambra_42": [
    "1e-4",
    "6d704bdfaf8cf6b0fc2a856e8198a615f6cc4d13bf6ab539e4f210f4fad3bb98",
    0.986900691900692,
    0.9172437151889208
   ],
   "Borno_Anambra_123": [
    "1e-4",
    "783e96f96630ef67fb25f594a4441df5600829c4a7f4b02beb42a7e9e94c7d00",
    0.9216168091168092,
    0.7427178985398164
   ],
   "Borno_Anambra_456": [
    "1e-4",
    "62c23d0cf72f401eea27dded16b147c2415c67a8bb95d81cf62e45db44083ea9",
    0.9753663003663005,
    0.9032816498569922
   ],
   "Borno_Anambra_789": [
    "1e-4",
    "2af7c6d09d89ca07271a4e262deb661da7a7d56aa5fb66bc6c57baeb3f7db47b",
    0.9111945461945462,
    0.6979903657985849
   ],
   "Borno_Anambra_2024": [
    "1e-4",
    "f45bbcd4b4e80c567c9ad3d75ba04c1920f39a62a071f63a0709af405c1eb3ee",
    0.9708017908017909,
    0.883599277434894
   ],
   "Borno_Kogi_42": [
    "1e-4",
    "02b35c3c68c3ad91c5fcf3c3bef7be80eaa6b4dcbad69a194ea9a0870177b872",
    0.9379,
    0.8600376647834275
   ],
   "Borno_Kogi_123": [
    "1e-4",
    "72d8657851fd346e11b942f5e998301890c9a712b0707c817048cc98a803b3f9",
    0.8146679012345679,
    0.7868173258003767
   ],
   "Borno_Kogi_456": [
    "1e-4",
    "b3c0ba086990d02e3808570f5c677ce92963b50ff89679611361338a5fb0f2e0",
    0.9073987654320989,
    0.853653483992467
   ],
   "Borno_Kogi_789": [
    "1e-4",
    "a8ad28a2dcfc6c922dadb3df1d99ac9677d55b19e5283c803af478293f38723e",
    0.8084179012345679,
    0.7638418079096044
   ],
   "Borno_Kogi_2024": [
    "1e-4",
    "6f430e0f4fcb0b0cbf07f92f97c792425aab2e40e1ac77bedd313749b5165c1b",
    0.8955833333333334,
    0.8627683615819208
   ],
   "Borno_Sokoto_42": [
    "1e-4",
    "a8f23eb73a9fda747d74ede367465d016de252335a8440b32580caacff03033f",
    0.9674542897327708,
    0.7982594936708861
   ],
   "Borno_Sokoto_123": [
    "1e-4",
    "3d541b606fe65935b5547dee056d97cc6b5a237e62984b42605234dcda0f6e49",
    0.9708016877637132,
    0.796875
   ],
   "Borno_Sokoto_456": [
    "1e-4",
    "73311f7aaf2352095f34a1013afb1442d4b907e6e94b5387c91deda6a922fad3",
    0.970239099859353,
    0.7941060126582279
   ],
   "Borno_Sokoto_789": [
    "1e-4",
    "bdef07c7ff3d2d507d7142b13b39ea4d9fdfd9e65b60b5bc0e0b827e8f6208d6",
    0.9722925457102672,
    0.8338607594936709
   ],
   "Borno_Sokoto_2024": [
    "1e-4",
    "71398a30c9feeb2fe948f1a1973b922ed74e8bc197c54e858c0bb90a153fb018",
    0.970014064697609,
    0.8119066455696202
   ],
   "Kogi_Anambra_42": [
    "1e-5",
    "27730593fd824b71841c85c6fb18843535f69ca3021ca61043e37795ad6b7ea6",
    0.9932865282865284,
    0.9250715038386272
   ],
   "Kogi_Anambra_123": [
    "1e-5",
    "9aa6b082fb9144124e0d5d45b8b02e537c725fc1f9be28e1276e0e47a167c4cf",
    0.9934574684574684,
    0.9203673039289478
   ],
   "Kogi_Anambra_456": [
    "1e-5",
    "0edaa30fb48d914eb156c09bf6a21f0250999e47f5ba172b371a39e1abcf42f0",
    0.9923178673178674,
    0.9245446334487428
   ],
   "Kogi_Anambra_789": [
    "1e-5",
    "b5eb31a16231f53db8fbec0f0e107aa3c51bc5cdebdfc6f0040d5b41ab6e758a",
    0.9885897435897436,
    0.903695619449044
   ],
   "Kogi_Anambra_2024": [
    "1e-5",
    "cfd7532596d91a411264f7502418c2cd091780bee875fcdf7392ecffc88f0c3e",
    0.992952787952788,
    0.919087761553515
   ],
   "Kogi_Borno_42": [
    "1e-5",
    "ec97f51b83eda4aa2783f6e026e695f8f0e71214e5bbecd04d9de443a5df5beb",
    0.8281913580246913,
    0.6869867549668873
   ],
   "Kogi_Borno_123": [
    "1e-5",
    "e7d8246f8bda32eaea053d1440cce07d269a6c650896bdf335041658233f182f",
    0.7985882716049383,
    0.6666004415011038
   ],
   "Kogi_Borno_456": [
    "1e-5",
    "07338294920d20907df3fd164299b0ec2adc0c639c7faa41391b08b883d1016f",
    0.9075938271604936,
    0.7482376747608535
   ],
   "Kogi_Borno_789": [
    "1e-5",
    "6850385a229663ae2631607018241b88537aa0d5483e310faea8af37a3067386",
    0.7395839506172841,
    0.6382855040470935
   ],
   "Kogi_Borno_2024": [
    "1e-5",
    "70a1d24d74b3416a83631545402d4b58c6b206e01fd634c4082c542fa3fb83a5",
    0.9091604938271604,
    0.7443487858719646
   ],
   "Kogi_Sokoto_42": [
    "1e-5",
    "6abc8d0e9f086f492a46d8db452e6d362b5ec7459c8acdaf41796aec12a4dd08",
    0.7853023909985936,
    0.7138053797468354
   ],
   "Kogi_Sokoto_123": [
    "1e-5",
    "36f335370c8846c7bd21650c5a4cdcef23c0a8030f2398d8394ffbd8dc6b4d05",
    0.6858977965307079,
    0.6503164556962026
   ],
   "Kogi_Sokoto_456": [
    "1e-5",
    "89c1ff56f642d6010eda77580a81b09486bb875d617de4f09c38f7b192743d60",
    0.89230192217534,
    0.7889636075949367
   ],
   "Kogi_Sokoto_789": [
    "1e-5",
    "453e91700597040346fc116d14b6afb9770056e75d5cac7ac2395711398b9a93",
    0.8737177684013127,
    0.7816455696202532
   ],
   "Kogi_Sokoto_2024": [
    "1e-5",
    "4cb97439cd7f1ee991f5b76a67951687378000df7111ff3a63ca68060d81d683",
    0.9381247069854664,
    0.8156645569620253
   ],
   "Sokoto_Anambra_42": [
    "1e-4",
    "2ae1678d8ac88130d61781c7d4ae9c4f51909292f5d877342a56789f528c30e0",
    0.9936833536833536,
    0.9370766220081288
   ],
   "Sokoto_Anambra_123": [
    "1e-4",
    "dc92c66d31ea4312cb7bcca75ca10caa8b4623e2cc6e9fc42817f2d21e48ce0c",
    0.9721214896214896,
    0.7675937076622009
   ],
   "Sokoto_Anambra_456": [
    "1e-4",
    "fa903df573f418e7e0081792efe1dfe6ab2eb5a734404e16354b0be0d4702d14",
    0.9770614570614572,
    0.8955291284058408
   ],
   "Sokoto_Anambra_789": [
    "1e-4",
    "a3ac570eef2a238e9570a763989c0edc28de912d73cb057548b847514cc12c90",
    0.9844871794871796,
    0.9032063826584372
   ],
   "Sokoto_Anambra_2024": [
    "1e-4",
    "ac2be681810b79c35b90fefce898aeee2c0c5209818c8ccfae2c009d5cacb995",
    0.9604049654049654,
    0.7120653319283456
   ],
   "Sokoto_Borno_42": [
    "1e-4",
    "ffe7e79c2fd7498ccbd8b6c16e32dd8a67d01bd98cb5098c7244ca5929b8be71",
    0.9051123456790122,
    0.7411479028697571
   ],
   "Sokoto_Borno_123": [
    "1e-4",
    "d77d5bf98ed2c67877aa06cc2e1a16f7cfb10968ca66922b99159920fe38b7d2",
    0.8731123456790123,
    0.7197424576894775
   ],
   "Sokoto_Borno_456": [
    "1e-4",
    "435af73367fe96b02fdc6e980f11b8579e440d30e2eb80fd0f9c9847d3f824ab",
    0.8959432098765431,
    0.6998086828550404
   ],
   "Sokoto_Borno_789": [
    "1e-4",
    "5e5f30da12c27e7007e9ac0823e0168db0ef160cf43af15a5dabb40fe2f339e9",
    0.8692962962962963,
    0.7108830022075054
   ],
   "Sokoto_Borno_2024": [
    "1e-4",
    "99e213077158c6d56aa51d2a7a4ac9b88b29f2a5c3fd7e7370a399a9f2ec1b8f",
    0.8748913580246914,
    0.6815415746872702
   ],
   "Sokoto_Kogi_42": [
    "1e-4",
    "adee04baa9d8ed9962f0a248406e3b7a051673076936d13c0776817bdb583483",
    0.9755493827160494,
    0.8834274952919021
   ],
   "Sokoto_Kogi_123": [
    "1e-4",
    "7693049a509fec33aab5a6940a5d32d32d7efe955c10749265b4808968c08c88",
    0.950475925925926,
    0.8175612052730697
   ],
   "Sokoto_Kogi_456": [
    "1e-4",
    "dcad1dbe6360672f5dd1855eac9d22011cc1c20ac4f581eae0c76174a4fbbaec",
    0.9340456790123458,
    0.7727306967984934
   ],
   "Sokoto_Kogi_789": [
    "1e-4",
    "38083e949462be85b4cbc3769195f781cff5efb5e95d4b1c20d519417d8cfde6",
    0.9272395061728396,
    0.7492749529190207
   ],
   "Sokoto_Kogi_2024": [
    "1e-4",
    "332e62ca06bd8b87c61056066f14764bde5189bfce5d6bb5ca2d68d4edf455bb",
    0.9527944444444444,
    0.8025517890772129
   ]
  }
 }
}
# fmt: on
def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def masks(d):
    # searchsorted(side='left') puts an observation exactly on an edge in the lower bin.
    i = np.searchsorted([1.0, 2.0, 5.0, 10.0], d, side="left")
    return {
        "full": np.ones(len(d), bool),
        "<=2": d <= 2,
        ">2": d > 2,
        **{k: i == j for j, k in enumerate(BINS)},
    }


def auc_per_negative(y, p):
    a = np.sort(p[y == 1])
    x = p[y == 0]
    lo = np.searchsorted(a, x, side="left")
    hi = np.searchsorted(a, x, side="right")
    return 1 - (lo + hi) / (2.0 * len(a))


def check_arrays(y, d, t):
    check(
        y.ndim == 1 and d.shape == y.shape and np.isin(y, [0, 1]).all(),
        t + " label or distance shape",
    )
    check(np.isfinite(d).all() and (d >= 0).all(), t + " invalid distances")
    check(
        [int(y.sum()), int((y == 0).sum()), int(((y == 0) & (d <= 2)).sum())] == REF["counts"][t],
        t + " wrong split counts",
    )


def inputs(root):
    result = {}
    for t in Z:
        base = root / "bench_cache"
        paths = [base / (t + "_test_" + k + ".npy") for k in ["y", "dist_km"]]
        check(
            [sha(p) for p in paths] == REF["hash"][t],
            t + " cache hash changed since original factorial export",
        )
        y, d = [np.load(p, allow_pickle=False) for p in paths]
        check_arrays(y, d, t)
        result[t] = (y, d, masks(d[y == 0]))
    return result


def score(y, p, m):
    check(
        p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
        "invalid scores",
    )
    v = auc_per_negative(y, p)
    a = {g: float(v[q].mean()) if q.any() else None for g, q in m.items()}
    for key, parts in [("full", BINS), ("<=2", BINS[:2]), (">2", BINS[2:])]:
        if a[key] is None:
            continue
        q = sum(a[b] * m[b].sum() for b in parts if a[b] is not None) / m[key].sum()
        check(abs(q - a[key]) < 1e-12, "AUC reconstruction failed for " + key)
    return a, v


def elev(root, t, y, d):
    x = np.load(root / "bench_cache" / (t + "_test.npy"), allow_pickle=False, mmap_mode="r")
    check(x.shape == (len(y), 25, 16, 32, 32), "unexpected terrain cache for " + t)
    h = np.empty(len(y))
    for i in range(0, len(y), 32):
        g = np.asarray(x[i : i + 32, :, 12, :, :], dtype=np.float32)
        valid = np.isfinite(g)
        n = valid.sum((2, 3))
        a = np.where(valid, g, 0).sum((2, 3), dtype=np.float64) / np.maximum(n, 1)
        k = (n > 0).sum(axis=1)
        h[i : i + len(g)] = np.where(k > 0, a.sum(axis=1) / np.maximum(k, 1), np.nan)
    chk = [np.nanmean(h[q]) for q in (y == 1, y == 0, (y == 0) & (d <= 2))]
    check(np.allclose(chk, REF["elev"][t], atol=1e-5, rtol=0), t + " elevation check failed")
    return h


def overlap(h, m, width):
    # Standardize both negative populations to the shared histogram of elevation.
    valid = np.isfinite(h)
    strata = np.floor(np.where(valid, h, 0) / width)
    a = m["<=2"] & valid
    b = m[">2"] & valid
    w = np.zeros((2, len(h)))
    for j in np.intersect1d(strata[a], strata[b]):
        x = a & (strata == j)
        z = b & (strata == j)
        n = min(x.sum(), z.sum())
        w[0, x] = n / x.sum()
        w[1, z] = n / z.sum()
    if w[0].sum() == 0:
        return None, None
    support = int(round(w[0].sum()))
    w = w / w.sum(axis=1, keepdims=True)
    check(np.allclose(w.sum(axis=1), 1), "invalid weights")
    for j in np.unique(strata[valid]):
        u = w[:, strata == j].sum(axis=1)
        check(abs(u[0] - u[1]) < 1e-10, "unbalanced elevation strata")
    summary = {"overlap_mass_per_group": support}
    for k, label in enumerate(("near", "far")):
        summary[label + "_retained"] = int((w[k] > 0).sum())
        summary[label + "_effective_n"] = float(1 / np.sum(w[k] ** 2))
        summary[label + "_weighted_elevation_m"] = float(np.dot(w[k], np.where(valid, h, 0)))
    return w, summary


def locate(root, name, s, t, i):
    tgt = f"pred_test_{s}_to_{t}_seed{i}.npz"
    if name in BASE:
        return root / "results_bench" / BASE[name] / s / tgt
    code = EXTRA[name]
    rate = REF["extra"][code][f"{s}_{t}_{i}"][0]
    if code == "vit_L":
        folder = "scratch" if rate == "1e-4" else "scratch_lr1e-5"
        return root / "results_bench_variants" / folder / "prithvi_finetune_aux" / s / tgt
    home = root / "results_rse_arch_v1" / "fits" / code / rate / s / str(i)
    run = (home / json.loads((home / "complete.json").read_text())["attempt"]).resolve()
    check(home.resolve() in run.parents, "attempt path outside fit")
    return run / (t + "_test.npz")


def model(root, name, data, weights, verify=True):
    lines = []
    audit = []
    terrain = []
    for s, t in DIRECTIONS:
        y, d, m = data[t]
        for i in SEEDS:
            path = locate(root, name, s, t, i)
            digest = sha(path)
            with np.load(path, allow_pickle=False) as p:
                check(np.array_equal(y, p["y"]), f"label order mismatch: {path.name}")
                a, q = score(y, p["p"], m)
            key = dict(model=name, source=s, target=t, seed=i)
            c = "pt_fixed" if name == "Prithvi FT + aux." else EXTRA.get(name)
            if verify and c:
                rate, sha0, f, n = REF["extra"][c][f"{s}_{t}_{i}"]
                check(
                    digest == sha0 and max(abs(a["full"] - f), abs(a["<=2"] - n)) < 1e-5,
                    "prior audit mismatch " + str(key),
                )
            lines.append(dict(**key, **a))
            audit.append(
                dict(**key, file_sha256=digest, labels_ok=True, bin_reconstruction_ok=True)
            )
            for width, w in weights.get(t, {}).items():
                near, far = w @ q
                terrain.append(
                    dict(**key, width_m=width, near=near, far=far, far_minus_near=far - near)
                )
    if verify and name in BASE:
        for s, t in DIRECTIONS:
            score0 = mean(r["full"] for r in lines if r["source"] == s and r["target"] == t)
            check(
                abs(score0 - REF["checks"][name][s + "_" + t]) <= 0.00051,
                f"Table S6 mismatch {s} to {t}: {score0:.7f}",
            )
        for g, expected in zip(["full", "<=2"], REF["means"][name]):
            v = mean(r[g] for r in lines)
            check(abs(v - expected) <= 0.00051, f"Table 6 mismatch {name} {g}: {v:.7f}")
    return lines, audit, terrain


def avg(rows, key):
    v = [r[key] for r in rows]
    return mean(v) if v and None not in v else None


def aggregate(rows, cols, keys):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[c] for c in keys)].append(r)
    return [dict(zip(keys, k), **{c: avg(sub, c) for c in cols}) for k, sub in by.items()]


def figure(dst, overall, targets, names, counts):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    colors = [
        "#006d9c",
        "#6598bd",
        "#83628c",
        "#c05222",
        "#007965",
        "#b8890c",
        "#754530",
        "#465568",
    ]
    f, ax = plt.subplots(2, 2, figsize=(11.8, 8), sharey=True)
    series = {(r["model"], r["target"]): r for r in targets}
    v = [series[n, t][k] for t in Z for n in names for k in BINS if series[n, t][k] is not None]
    for t, a in zip(Z, ax.flat):
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(axis="y", alpha=0.24)
        for i, n in enumerate(names):
            a.plot(
                range(5),
                [series[n, t][k] for k in BINS],
                "-",
                color=colors[i],
                marker="os^Dvx+P"[i],
                ms=4.6,
                lw=1.2,
                label=n,
            )
        a.set_xticks(range(5))
        a.set_xticklabels([b + "\n" + str(counts[t, b]) for b in BINS])
        a.set_ylim(max(0, min(0.48, min(v) - 0.05)), 1.02)
        a.set_xlim(-0.2, 4.2)
    for a in ax[:, 0]:
        a.set_ylabel("Mean transfer AUC")
    f.legend(*ax[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    f.text(
        0.5, 0.036, "Negative patch distance (km) and unique negative count per target", ha="center"
    )
    f.text(
        0.5,
        0.011,
        "First bin includes 0. Upper edges included. Empty bins have no estimate. Lines connect category means.",
        ha="center",
        size=9,
    )
    f.subplots_adjust(left=0.073, right=0.985, top=0.875, bottom=0.143, wspace=0.105, hspace=0.33)
    f.savefig(dst / "distance_by_target.pdf")
    f.savefig(dst / "distance_by_target.png", dpi=250)
    plt.close(f)


def analyse(root, dst, optional=True, terrain=True):
    data = inputs(root)
    print("Input hashes and all four test splits verified.", flush=True)
    support = []
    counts = {}
    weights = {}
    match = []
    warnings = []
    for t, (y, d, m) in data.items():
        h = None
        if terrain and (root / "bench_cache" / (t + "_test.npy")).exists():
            try:
                h = elev(root, t, y, d)
            except Exception as e:
                warnings.append(t + " elevation check failed: " + str(e))
        if h is not None:
            weights[t] = {}
            for width in (5, 10, 20):
                w, stats = overlap(h[y == 0], m, width)
                if w is None:
                    warnings.append(f"{t} no elevation overlap at width {width} m")
                    continue
                weights[t][width] = w
                match.append(dict(target=t, width_m=width, **stats))
        for k in GROUPS:
            b = m[k]
            count = int(b.sum())
            counts[t, k] = count
            row = dict(
                target=t,
                group=k,
                positive=int(y.sum()),
                negative=count,
                below_30=int(count < 30),
                zero_km=int(((d[y == 0] == 0) & b).sum()),
            )
            if h is not None and count:
                v = h[y == 0][b]
                row.update(
                    valid_elevation=int(np.isfinite(v).sum()),
                    elevation_gap_m=(
                        float(np.nanmean(v) - np.nanmean(h[y == 1]))
                        if np.isfinite(v).any()
                        else None
                    ),
                )
            support.append(row)
        print(
            t,
            "positive",
            int(y.sum()),
            "negatives by bin",
            [counts[t, b] for b in BINS],
            flush=True,
        )
    for r in support:
        r.setdefault("valid_elevation", None)
        r.setdefault("elevation_gap_m", None)
    save(dst / "sample_support.csv", support)
    save(dst / "elevation_support.csv", match)
    results = []
    checks = []
    adjusted = []
    names = []
    failed = []
    for name in list(BASE) + (list(EXTRA) if optional else []):
        try:
            lines, audit, extras = model(root, name, data, weights)
            print(
                "Verified",
                name,
                "full %.6f near %.6f far %.6f" % tuple(avg(lines, k) for k in GROUPS[:3]),
                flush=True,
            )
            results.extend(lines)
            checks.extend(audit)
            adjusted.extend(extras)
            names.append(name)
        except Exception as e:
            if name in BASE:
                failed.append(name)
            msg = name + " omitted: " + str(e).replace(str(root) + "/", "")
            print(msg, flush=True)
            warnings.append(msg)
    if not weights:
        warnings.append(
            "No elevation results. Raw cached test images were absent or terrain checks were disabled."
        )
    if failed:
        warnings.append("Incomplete benchmark. Do not claim all eight models passed.")
    dirs = aggregate(results, GROUPS, ["model", "source", "target"])
    targ = aggregate(dirs, GROUPS, ["model", "target"])
    full = aggregate(dirs, GROUPS, ["model"])
    for r in full:
        chosen = [x for x in dirs if x["model"] == r["model"]]
        check(len(chosen) == 12, "missing directions")
        r["far_higher_directions"] = sum(x[">2"] > x["<=2"] for x in chosen)
        valid = [x for x in chosen if all(x[b] is not None for b in BINS)]
        r["directions_all_five"] = len(valid)
        r["nondecreasing_directions"] = sum(
            all(x[j] >= x[i] for i, j in zip(BINS, BINS[1:])) for x in valid
        )
        for b in BINS:
            r["n_dirs_" + b] = sum(x[b] is not None for x in chosen)
        print(
            r["model"], " ".join("NA" if r[b] is None else f"{r[b]:.4f}" for b in BINS), flush=True
        )
    # Every cell is an equal-seed then equal-direction estimate. A missing target suppresses its full macro mean.
    sensitivity = []
    for name in names:
        data0 = [r for r in dirs if r["model"] == name]
        for t in list(Z) + ["Kogi-Anambra pair"]:
            sub = [
                r
                for r in data0
                if (
                    r["target"] != t
                    if t in Z
                    else {r["source"], r["target"]} != {"Kogi", "Anambra"}
                )
            ]
            sensitivity.append(
                dict(model=name, omit=t, directions=len(sub), **{b: avg(sub, b) for b in GROUPS})
            )
    contrasts = []
    index = {(r["model"], r["source"], r["target"]): r for r in dirs}
    for left, right in PAIRS:
        if left not in names or right not in names:
            continue
        for k in GROUPS:
            diffs = [
                index[left, s, t][k] - index[right, s, t][k]
                for s, t in DIRECTIONS
                if index[left, s, t][k] is not None and index[right, s, t][k] is not None
            ]
            contrasts.append(
                dict(
                    left=left,
                    right=right,
                    group=k,
                    directions=len(diffs),
                    left_higher=sum(x > 0 for x in diffs),
                    mean_gap=mean(diffs) if len(diffs) == 12 else None,
                )
            )
    save(dst / "by_seed.csv", results)
    save(dst / "by_direction.csv", dirs)
    save(dst / "by_target.csv", targ)
    save(dst / "means.csv", full)
    save(dst / "contrasts.csv", contrasts)
    save(dst / "sensitivity.csv", sensitivity)
    save(dst / "file_checks.csv", checks)
    if adjusted:
        cols = ["near", "far", "far_minus_near"]
        ac = aggregate(adjusted, cols, ["model", "width_m", "source", "target"])
        save(dst / "elevation_by_direction.csv", ac)
        save(dst / "elevation_by_target.csv", aggregate(ac, cols, ["model", "width_m", "target"]))
        save(
            dst / "elevation_means.csv",
            [
                r
                for r in aggregate(ac, cols, ["model", "width_m"])
                if sum(a["width_m"] == r["width_m"] and a["model"] == r["model"] for a in ac) == 12
            ],
        )
    if not failed:
        try:
            figure(dst, full, targ, list(BASE), counts)
        except Exception as e:
            warnings.append("Chart unavailable: " + str(e))
    report = dict(
        benchmark_complete=not failed,
        verified=names,
        required_omissions=failed,
        notes=warnings,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )
    (dst / "status.json").write_text(json.dumps(report, indent=2))
    (dst / "README.txt").write_text(NOTES, encoding="utf-8")
    return not failed


NOTES = """The five groups are [0,1], (1,2], (2,5], (5,10], (10,infinity) km.
Use the original projected-grid distance from a patch center to the nearest mapped flood pixel. A patch with fewer than six flooded pixels may have center distance zero.
All target positives are kept in every bin. The original full and <=2 tests remain as references. >2 is the disjoint complement, not the full set.
AUC is the mean fraction of positive scores above each negative score with half credit for ties. Reconstruct the full and near AUC by weighting bins by their negative counts WITHIN each run.
Average five seeds per direction, then give equal weight to directions. Target summaries average three incoming directions. No pooling of scores, no imputation. Empty bins have blank AUC. A missing direction suppresses the corresponding 12-direction mean. The below-30 flag is descriptive only. Report counts, target dependence and possible nonmonotonicity. Do not treat shared targets or seeds as independent geographic replicates.
The first eight rows are the original benchmark when status.json confirms completion. The last three, if available, are exploratory source-selected models. Verify against rounded Tables 6 and S6, cache digests, prediction order by label vector and archived run digests where available. No patch IDs exist in the prediction archives, so label checks cannot exclude every within-class permutation.
Optional elevation analysis compares <=2 with >2 km. Use held-out patch mean elevation across available annual means (channel 12, zero based). Within each target, use 10 m strata anchored at 0 m, with 5 m and 20 m sensitivity checks. Reweight both negative groups to the same stratum mass proportional to the smaller count in each stratum. Keep all positives. Report common support, effective sample sizes and residual elevation imbalance. Does not match on HAND or remove unmeasured confounding. Treat estimates as descriptive.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", choices=["run", "plan"], default="run")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--no-elevation", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == "plan":
        data = inputs(root)
        for t, (_, _, m) in data.items():
            print(t, [int(m[b].sum()) for b in BINS])
        for n in BASE:
            print(
                n,
                sum(locate(root, n, s, t, i).is_file() for s, t in DIRECTIONS for i in SEEDS),
                "/60",
            )
        return
    dst = root / "results_isprs_bins" / dt.datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst.mkdir(parents=True, exist_ok=False)
    print("Writing", dst, flush=True)
    ok = analyse(root, dst, not args.benchmark_only, not args.no_elevation)
    out = dst.parent / ("ISPRS_Bins_" + dst.name + ".zip")
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
        for a in sorted(dst.iterdir()):
            z.write(a, a.name)
        z.write(__file__, "isprs_bins.py")
    with zipfile.ZipFile(out) as z:
        check(z.testzip() is None, "ZIP integrity error")
    print("Complete benchmark" if ok else "INCOMPLETE - check status.json")
    print("Export", out)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
