# Required libs
import random
import numpy as np
import tensorflow as tf
from deap import base, creator, tools, algorithms
import mujoco

# ---------- Utility: Distance ----------
def xy_displacement(xy1, xy2):
    return ((xy1[0] - xy2[0])**2 + (xy1[1] - xy2[1])**2)**0.5

# ---------- Build TF model (policy) ----------
def build_policy(input_dim, output_dim, hidden_units=(64,64), activation="tanh"):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(input_dim,)))
    for h in hidden_units:
        model.add(tf.keras.layers.Dense(h, activation=activation))
    # final layer -> output_dim, linear activation (raw actions)
    model.add(tf.keras.layers.Dense(output_dim, activation=None))
    # build model (call it once so weights are initialized)
    model(np.zeros((1, input_dim), dtype=np.float32))
    return model

# ---------- Flatten / unflatten model weights ----------
def flatten_weights(model):
    """Return (flat_vector, shapes) so we can reconstruct later."""
    weights = model.get_weights()
    shapes = [w.shape for w in weights]
    flat = np.concatenate([w.flatten() for w in weights]).astype(np.float32)
    return flat, shapes

def unflatten_weights(flat_vector, shapes):
    weights = []
    idx = 0
    for s in shapes:
        size = int(np.prod(s))
        part = flat_vector[idx: idx + size]
        weights.append(part.reshape(s).astype(np.float32))
        idx += size
    return weights

def set_model_weights_from_vector(model, flat_vector, shapes):
    weights = unflatten_weights(flat_vector, shapes)
    model.set_weights(weights)

# ---------- EA / DEAP setup ----------
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# We'll fill attr and individual registration after we know weight length

# Genetic operators (we will operate on the flat vector represented as list)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.05, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# ---------- Evaluation: run MuJoCo episode with policy weights ----------
def make_eval_function(model, shapes, model_path="your_robot.xml",
                       sim_steps=200, to_track=(5.0, 5.0), obs_slice=(0,6)):
    """
    Returns a function eval_fn(individual) that sets model weights and runs a sim episode.
    - obs_slice: tuple (n_qpos, n_qvel) or just total obs length used by the model; you can adjust.
    """
    model_input_dim = model.input_shape[1]
    n_ctrl = model.output_shape[1]
    target = np.array(to_track, dtype=np.float32)

    # Load model once and reuse? Better to create a fresh MjData each eval to avoid state carryover
    def eval_fn(individual):
        flat = np.array(individual, dtype=np.float32)
        # set model weights
        set_model_weights_from_vector(model, flat, shapes)

        # load model+data
        mj_model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(mj_model)

        # control callback using our TF model
        def ea_control(m, d):
            # Build observation vector (customize this to your robot)
            # Example: use first few qpos and qvel as state. Adjust indices appropriately.
            qpos_len = min(3, m.nq)   # example: first 3 qpos
            qvel_len = min(3, m.nv)   # example: first 3 qvel
            obs = np.zeros((1, model_input_dim), dtype=np.float32)

            # Try to safely extract qpos/qvel slices (customize for your robot)
            qpos = np.asarray(d.qpos[:qpos_len]).reshape(1, -1).astype(np.float32)
            qvel = np.asarray(d.qvel[:qvel_len]).reshape(1, -1).astype(np.float32)
            # concatenate; if dims mismatch, pad with zeros
            concat = np.concatenate([qpos, qvel], axis=1)
            if concat.shape[1] < model_input_dim:
                pad = np.zeros((1, model_input_dim - concat.shape[1]), dtype=np.float32)
                obs = np.concatenate([concat, pad], axis=1)
            else:
                obs = concat[:, :model_input_dim]

            # Predict action with TF (disable training behavior)
            action = model(obs, training=False).numpy().reshape(-1)
            # Clip to actuators count and set
            n_ctrl = m.nu
            action = np.nan_to_num(action)
            if action.size >= n_ctrl:
                d.ctrl[:] = action[:n_ctrl]
            else:
                # pad with zeros if fewer outputs than actuators
                temp = np.zeros(n_ctrl, dtype=np.float32)
                temp[:action.size] = action
                d.ctrl[:] = temp

        mujoco.set_mjcb_control(ea_control)

        # reset state if needed
        mujoco.mj_resetData(mj_model, data)

        # Run sim
        for _ in range(sim_steps):
            mujoco.mj_step(mj_model, data)

        # compute fitness: distance between robot XY and target
        # This depends on your model; I assume qpos[0], qpos[1] = x,y
        robot_xy = np.array(data.qpos[:2], dtype=np.float32)
        fitness = xy_displacement(robot_xy, target)

        # clear callback to avoid side effects (optional)
        mujoco.set_mjcb_control(None)

        return (float(fitness),)

    return eval_fn

# ---------- Putting it all together ----------
def run_ea_with_tf_policy(model_path="your_robot.xml",
                          gens=20, pop_size=20, sim_steps=200,
                          hidden_units=(64,64), activation="tanh"):

    # Prepare a temporary model to discover weight sizes. Decide input/output dims:
    # Set these appropriately for your robot / observation/action space:
    input_dim = 6   # example: 3 qpos + 3 qvel
    output_dim = 4  # example: number of actuators (m.nu)
    policy = build_policy(input_dim, output_dim, hidden_units=hidden_units, activation=activation)
    flat, shapes = flatten_weights(policy)
    W = flat.size
    print("Policy vector length:", W)

    # Register individuals now that we know size
    # gene values initial range: small normal around 0
    def init_gene():
        return random.uniform(-0.5, 0.5)

    toolbox.register("attr_float", init_gene)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=W)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Prepare evaluator that will use the SAME policy structure; we'll set weights each eval.
    eval_fn = make_eval_function(policy, shapes, model_path=model_path, sim_steps=sim_steps, to_track=(5.0,5.0))
    toolbox.register("evaluate", eval_fn)

    # Create population and run EA
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", lambda fits: sum(fits)/len(fits))
    stats.register("min", min)
    stats.register("max", max)

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=gens,
                                   stats=stats, halloffame=hof, verbose=True)

    # After evolution, set the best weights into the policy and save it
    best_vector = np.array(hof[0], dtype=np.float32)
    set_model_weights_from_vector(policy, best_vector, shapes)
    policy.save("best_policy.tf")   # save TF model for later use
    print("Saved best policy to best_policy.tf")
    return pop, log, hof, policy

# Example run (tweak parameters as you need)
if __name__ == "__main__":
    run_ea_with_tf_policy(model_path="your_robot.xml",
                          gens=10, pop_size=12, sim_steps=300,
                          hidden_units=(64, 32))
