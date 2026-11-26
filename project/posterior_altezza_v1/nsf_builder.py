#!/usr/bin/env python3
"""Architettura NSF ricostruita dal checkpoint ufficiale, e NSF6 a 6 ingressi.

Distinzione esplicita fra cio che e OSSERVATO nel checkpoint ufficiale, cio che e
DERIVATO dai suoi numeri e cio che e SCELTO per questo esperimento. Nessuna voce
viene presentata come osservata se non lo e.

Osservato (rappresentazione testuale del checkpoint, audit:
`outputs/allineamento_v2_review/audit.json`):
- 10 trasformazioni nel Flow: 5 x PiecewiseRationalQuadraticCouplingTransform
  alternate a 5 x LULinear;
- ogni coupling: ResidualNet con 2 ResidualBlock, context_layer Linear(25, 50),
  hidden 50, final_layer Linear(50, 406);
- `_embedding_net`: FCEmbedding con Linear(4, 100), ReLU, Linear(100, 25), ReLU.

Derivato dai numeri osservati:
- num_bins: `out_features = (theta_dim/2) * (3*num_bins - 1)`; con 406 e 28
  parametri si ottiene 10 (derivazione `infer_num_bins`, verificata nei test sul
  file di audit reale).

Scelto per l'esperimento (dichiarato, non osservato):
- input della embedding a 6 dimensioni (le stesse 4 + 2), quindi NSF6;
- z_score_theta = 'none' e z_score_x = 'none': la standardizzazione esterna e
  gia fatta dal contratto, e il checkpoint non permette di distinguere uno
  z-score interno aggiuntivo;
- `sigmoid_theta` NON passato: non e osservabile dal checkpoint e non si
  supplisce con un valore inventato.
"""
import inspect
import json
import re

import feature_contract as fc

EMBEDDING_OUTPUT_DIM = 25
EMBEDDING_NUM_HIDDENS = 100
EMBEDDING_NUM_LAYERS = 2
HIDDEN_FEATURES = 50
NUM_TRANSFORMS = 5
TAIL_BOUND_DEFAULT = 3.0

OBSERVED_FROM_CHECKPOINT = {
    "density_estimator": "nsf",
    "num_transforms": NUM_TRANSFORMS,
    "hidden_features": HIDDEN_FEATURES,
    "residual_blocks_per_coupling": 2,
    "context_layer_in_features": EMBEDDING_OUTPUT_DIM,
    "embedding_class": "FCEmbedding",
    "embedding_chain": "Linear(input_dim,100) -> ReLU -> Linear(100,25) -> ReLU",
    "coupling_transform": "PiecewiseRationalQuadraticCouplingTransform",
    "source": "outputs/allineamento_v2_review/audit.json (repr del posterior_estimator)",
}

INFERRED_FROM_CHECKPOINT = {
    "num_bins": {
        "value": 10,
        "derivation": "final_layer out_features 406 = (28/2) * (3*num_bins - 1)",
        "method": "infer_num_bins(final_layer_out_features, theta_dim)",
    },
    "tail_bound": {
        "value": TAIL_BOUND_DEFAULT,
        "status": "NON osservabile dalla repr: resta il default della libreria e "
                  "viene dichiarato come ipotesi, non come valore osservato",
    },
}

CHOSEN_FOR_THIS_EXPERIMENT = {
    "n_features": 6,
    "z_score_theta": "none",
    "z_score_x": "none",
    "sigmoid_theta": "non passato (non osservabile dal checkpoint)",
    "prior": "BoxUniform(0^28, 1^28) unitario; il theta fisico e mappato a mano "
             "con i limiti del prior originale",
    "embedding_output_dim": EMBEDDING_OUTPUT_DIM,
    "embedding_num_layers": EMBEDDING_NUM_LAYERS,
    "embedding_num_hiddens": EMBEDDING_NUM_HIDDENS,
}

FINAL_LAYER_RE = re.compile(
    r"final_layer\): Linear\(in_features=(\d+), out_features=(\d+)[,)]")
EMBEDDING_INPUT_RE = re.compile(
    r"\(_embedding_net\): FCEmbedding\(.*?Linear\(in_features=(\d+), out_features=(\d+)[,)]",
    re.DOTALL)


class ArchitectureError(ValueError):
    pass


def infer_num_bins(final_layer_out_features, theta_dim=fc.THETA_DIM):
    """num_bins dal numero di uscite del coupling: out = (dim/2) * (3*bins - 1)."""
    out_features = int(final_layer_out_features)
    theta_dim = int(theta_dim)
    if theta_dim % 2:
        raise ArchitectureError("La dimensione di theta deve essere pari per il coupling")
    if out_features % (theta_dim // 2):
        raise ArchitectureError(
            "Uscita del coupling non compatibile con la meta dei parametri: " +
            str(out_features))
    per_dimension = out_features // (theta_dim // 2)
    if (per_dimension + 1) % 3:
        raise ArchitectureError(
            "Uscita del coupling non compatibile con 3*bins-1: " + str(per_dimension))
    return (per_dimension + 1) // 3


def architecture_from_audit(audit_text, theta_dim=fc.THETA_DIM):
    """Deriva num_bins e input della embedding dalla repr REALE del checkpoint."""
    final_layer = FINAL_LAYER_RE.search(audit_text)
    embedding = EMBEDDING_INPUT_RE.search(audit_text)
    if not final_layer or not embedding:
        raise ArchitectureError(
            "repr del checkpoint senza final_layer/embedding riconoscibili: "
            "nessuna inferenza silenziosa")
    num_transforms = audit_text.count("PiecewiseRationalQuadraticCouplingTransform")
    num_lu = audit_text.count("LULinear()")
    return {
        "num_transforms": num_transforms,
        "num_lu_blocks": num_lu,
        "coupling_final_layer_out_features": int(final_layer.group(2)),
        "coupling_final_layer_in_features": int(final_layer.group(1)),
        "embedding_input_dim": int(embedding.group(1)),
        "embedding_first_hidden": int(embedding.group(2)),
        "num_bins": infer_num_bins(int(final_layer.group(2)), theta_dim),
        "theta_dim": int(theta_dim),
    }


def architecture_plan(n_features=6, embedding_out_dim=EMBEDDING_OUTPUT_DIM):
    """Argomenti esatti passati a `sbi.utils.get_nn_models.posterior_nn`."""
    plan = {
        "model": "nsf",
        "hidden_features": HIDDEN_FEATURES,
        "num_transforms": NUM_TRANSFORMS,
        "num_bins": INFERRED_FROM_CHECKPOINT["num_bins"]["value"],
        "z_score_theta": CHOSEN_FOR_THIS_EXPERIMENT["z_score_theta"],
        "z_score_x": CHOSEN_FOR_THIS_EXPERIMENT["z_score_x"],
        "embedding_net_kwargs": {
            "input_dim": int(n_features),
            "output_dim": int(embedding_out_dim),
            "num_layers": EMBEDDING_NUM_LAYERS,
            "num_hiddens": EMBEDDING_NUM_HIDDENS,
        },
    }
    if "sigmoid_theta" in plan:
        raise ArchitectureError("sigmoid_theta non deve comparire nel piano")
    return plan


def filter_supported_kwargs(signature, desired):
    """Tiene solo gli argomenti dichiarati dalla firma installata, e li registra."""
    parameters = set(signature.parameters)
    accepted = {key: value for key, value in desired.items() if key in parameters}
    dropped = sorted(key for key in desired if key not in parameters)
    return accepted, dropped


def builder_signature_record(plan, posterior_nn):
    """Verifica che TUTTI gli argomenti del piano siano dichiarati dalla firma."""
    desired = {key: value for key, value in plan.items()
               if key != "embedding_net_kwargs"}
    accepted, dropped = filter_supported_kwargs(inspect.signature(posterior_nn), desired)
    return {"accepted": sorted(accepted), "dropped": dropped,
            "signature": str(inspect.signature(posterior_nn)),
            "all_plan_arguments_supported": not dropped}


def build_posterior_nn(plan=None, torch_module=None):
    """Costruisce il builder NSF6 reale; richiede l'ambiente HPC (sbi/torch).

    Il prior NON viene passato a `posterior_nn`: la firma osservata
    dell'installazione non lo dichiara, e il builder di sbi ha bisogno solo delle
    forme dei batch (`batch_x`, `batch_y`). Passare argomenti non dichiarati
    verrebbe assorbito da `**kwargs` senza controllo: qui si preferisce non
    passarli affatto e registrare la scelta.
    """
    plan = plan or architecture_plan()
    try:
        import torch  # noqa: F401
        from sbi.neural_nets.embedding_nets import FCEmbedding
        from sbi.utils import get_nn_models
    except ImportError as exc:
        raise ArchitectureError(
            "sbi/torch non disponibili in questo ambiente: " + str(exc) +
            ". La costruzione reale della rete avviene solo nell'ambiente HPC.") from exc
    record = builder_signature_record(plan, get_nn_models.posterior_nn)
    if not record["all_plan_arguments_supported"]:
        raise ArchitectureError(
            "La firma installata di posterior_nn non dichiara: " +
            ", ".join(record["dropped"]) +
            ". Nessun adattamento automatico: la ricostruzione va rivista esplicitamente.")
    embedding = FCEmbedding(**plan["embedding_net_kwargs"])
    desired = {
        "model": plan["model"],
        "z_score_theta": plan["z_score_theta"],
        "z_score_x": plan["z_score_x"],
        "hidden_features": plan["hidden_features"],
        "num_transforms": plan["num_transforms"],
        "num_bins": plan["num_bins"],
        "embedding_net": embedding,
    }
    accepted, dropped = filter_supported_kwargs(
        inspect.signature(get_nn_models.posterior_nn), desired)
    if dropped:
        raise ArchitectureError(
            "Argomenti non dichiarati dalla firma installata: " + ", ".join(dropped))
    net = get_nn_models.posterior_nn(**accepted)
    record.update({"embedding_kwargs": plan["embedding_net_kwargs"],
                   "prior_passed_to_posterior_nn": False,
                   "passed_to_posterior_nn": sorted(accepted)})
    return net, record


def _modules(net):
    """Elenco (nome, modulo) dell'albero REALE; la repr non viene mai contata."""
    named = getattr(net, "named_modules", None)
    if not callable(named):
        raise ArchitectureError(
            "La rete non espone named_modules: la struttura va verificata sull'oggetto "
            "reale, non contando stringhe nella repr (PyTorch comprime le sequenze in "
            "'(0-1): 2 x ResidualBlock').")
    return [(name, module) for name, module in named()]


def _named_child(modules, suffix):
    for name, module in modules:
        if name == suffix or name.endswith("." + suffix):
            return module
    return None


def summarize_flow(net):
    """Numeri verificabili estratti dall'ALBERO DEI MODULI, mai dalla repr.

    PyTorch comprime i moduli consecutivi nella repr (`(0-1): 2 x ResidualBlock`):
    contare stringhe sottostima i blocchi. Qui si contano le classi reali e si
    leggono le dimensioni dai layer, quindi il controllo non dipende dalla
    formattazione.
    """
    modules = _modules(net)

    def count(class_name):
        return sum(1 for _, module in modules if type(module).__name__ == class_name)

    couplings = [module for _, module in modules if type(module).__name__ ==
                 "PiecewiseRationalQuadraticCouplingTransform"]
    embeddings = [module for _, module in modules
                  if type(module).__name__ == "FCEmbedding"]
    coupling_children = list(couplings[0].named_modules()) if couplings else []
    initial_layer = _named_child(coupling_children, "initial_layer")
    final_layer = _named_child(coupling_children, "final_layer")
    embedding_linears = []
    if embeddings:
        embedding_linears = [module for _, module in embeddings[0].named_modules()
                             if type(module).__name__ == "Linear"]
    try:
        n_parameters = int(sum(parameter.numel() for parameter in net.parameters()))
    except Exception:
        n_parameters = None
    return {
        "structure_source": "module tree (named_modules); la repr NON viene contata",
        "n_parameters": n_parameters,
        "coupling_transforms": len(couplings),
        "lu_transforms": count("LULinear"),
        "residual_blocks": count("ResidualBlock"),
        "residual_nets": count("ResidualNet"),
        "embedding_modules": len(embeddings),
        "embedding_linears": [(int(layer.in_features), int(layer.out_features))
                              for layer in embedding_linears],
        "embedding_input_dim": (int(embedding_linears[0].in_features)
                                if embedding_linears else None),
        "embedding_first_hidden": (int(embedding_linears[0].out_features)
                                   if embedding_linears else None),
        "embedding_output_dim": (int(embedding_linears[-1].out_features)
                                 if embedding_linears else None),
        "coupling_initial_layer_in_features": (int(initial_layer.in_features)
                                               if initial_layer is not None
                                               and hasattr(initial_layer, "in_features")
                                               else None),
        "coupling_final_layer_in_features": (int(final_layer.in_features)
                                             if final_layer is not None
                                             and hasattr(final_layer, "in_features")
                                             else None),
        "coupling_final_layer_out_features": (int(final_layer.out_features)
                                              if final_layer is not None
                                              and hasattr(final_layer, "out_features")
                                              else None),
        "repr_excerpt": repr(net)[:400],
    }


def build_probe_net(builder, n_features, torch_module, batch=2):
    """Costruisce una rete reale dal builder per ispezionarne la struttura.

    Ordine degli argomenti: in sbi 0.22 i builder per la densita posteriore
    prendono come PRIMO argomento il batch dei parametri (theta, 28 colonne) e
    come SECONDO il batch dell'osservazione (le feature, 6 colonne):
    `build_fn(batch_theta, batch_x)`. La stesura precedente passava le due matrici
    al contrario: avrebbe costruito un flow a 6 dimensioni con contesto a 28 senza
    errore immediato. La verifica strutturale (`assert_flow_contract`) controlla le
    dimensioni SEMANTICHE risultanti, quindi quell'errore non puo piu passare
    inosservato nemmeno se la libreria cambiasse i nomi dei parametri.
    """
    try:
        parameters = list(inspect.signature(builder).parameters)
    except (TypeError, ValueError):
        parameters = []
    theta = torch_module.zeros(int(batch), fc.THETA_DIM)
    features = torch_module.zeros(int(batch), int(n_features))
    names = set(parameters)
    if {"batch_theta", "batch_x"}.issubset(names):
        net = builder(batch_theta=theta, batch_x=features)
        call = "batch_theta=theta(28 colonne), batch_x=features"
    elif {"batch_x", "batch_y"}.issubset(names):
        net = builder(batch_x=theta, batch_y=features)
        call = ("batch_x=theta(28), batch_y=features (nomi storici: il primo argomento "
                "e comunque il batch dei parametri)")
    else:
        net = builder(theta, features)
        call = "posizionale: theta(28) primo, features secondo"
    return net, {"call": call, "parameter_names": parameters,
                 "first_argument": "theta (%d colonne)" % fc.THETA_DIM,
                 "second_argument": "features (%d colonne)" % int(n_features),
                 "theta_argument_columns": int(fc.THETA_DIM),
                 "features_argument_columns": int(n_features)}


def assert_flow_contract(summary, n_features=6, plan=None):
    """Verifica STRUTTURALE della rete costruita rispetto al piano dichiarato.

    Controlla le dimensioni SEMANTICHE: l'embedding deve ricevere esattamente
    `n_features` colonne, il dominio del coupling deve avere 28 dimensioni (14
    mascherate piu 14 trasformate, quindi 406 = 14*(3*10-1) uscite) e il contesto
    delle reti residue deve essere largo quanto l'uscita dell'embedding
    (39 = 14 + 25). Un ordine di argomenti invertito nella costruzione produce
    numeri diversi e viene intercettato qui.
    """
    plan = plan or architecture_plan(n_features)
    theta_half = fc.THETA_DIM // 2
    expected_final = theta_half * (3 * plan["num_bins"] - 1)
    context_dim = plan["embedding_net_kwargs"]["output_dim"]
    expected = {
        "coupling_transforms": plan["num_transforms"],
        "lu_transforms": plan["num_transforms"],
        "residual_blocks": 2 * plan["num_transforms"],
        "embedding_modules": 1,
        "embedding_input_dim": int(n_features),
        "embedding_first_hidden": EMBEDDING_NUM_HIDDENS,
        "embedding_output_dim": EMBEDDING_OUTPUT_DIM,
        "coupling_final_layer_in_features": plan["hidden_features"],
        "coupling_final_layer_out_features": expected_final,
        "coupling_initial_layer_in_features": theta_half + context_dim,
    }
    mismatches = {key: {"expected": value, "observed": summary.get(key)}
                  for key, value in expected.items() if summary.get(key) != value}
    if mismatches:
        raise ArchitectureError(
            "Rete costruita diversa dal piano dichiarato (verifica sull'albero dei "
            "moduli, non sulla repr): " +
            json.dumps(mismatches, indent=2))
    return expected
