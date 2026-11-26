"""Verifica del contratto di mutazione sul sorgente AutoMIND installato.

Riferimento: automind/sim/b2_models.py adaptive_exp_net_clustered, copia locale
work/automind_official_alignment. Non esegue o modifica il simulatore.
"""
import ast
import hashlib
import inspect
import textwrap


class SimulatorContractError(ValueError):
    pass


CONDITION = ('("n_clusters" not in param_dict_net.keys()) or '
             '(param_dict_net["n_clusters"] < 2) or '
             '(param_dict_net["R_pe2e"] == 1)')
ASSIGNMENTS = (
    'Q_ge_out = param_dict_neuron_E["Q_ge"]',
    'param_dict_neuron_E["Q_ge_out"] = Q_ge_out',
    'param_dict_neuron_E["Q_ge_in"] = Q_ge_out * param_dict_net["R_Qe2e"]',
)


def verify_source(source):
    tree = ast.parse(textwrap.dedent(source))
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and node.name == "adaptive_exp_net_clustered"]
    condition = ast.dump(ast.parse(CONDITION, mode="eval").body)
    branches = [node for function in functions for node in ast.walk(function)
                if isinstance(node, ast.If) and ast.dump(node.test) == condition]
    if len(branches) != 1:
        raise SimulatorContractError("Ramo della connettivita clustered non riconosciuto")
    observed = {ast.dump(node) for statement in branches[0].orelse
                for node in ast.walk(statement) if isinstance(node, ast.Assign)}
    for statement in ASSIGNMENTS:
        if ast.dump(ast.parse(statement).body[0]) not in observed:
            raise SimulatorContractError("Formula derivata AutoMIND diversa: " + statement)
    return {"verified": True, "function": "adaptive_exp_net_clustered",
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "formulas": list(ASSIGNMENTS), "condition_homogeneous": CONDITION}


def check_installed():
    from automind.sim import b2_models
    return verify_source(inspect.getsource(b2_models.adaptive_exp_net_clustered))
