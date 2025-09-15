import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Button
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
import random

# Configurable parameters
N_AGENTS = 60
FIELD_SIZE = 100
TIMESTEPS = 250
ANOMALY_PROB = 0.013
CLUSTER_EPS = 6
CLUSTER_MIN_SAMPLES = 5

np.random.seed(1)

class SwarmAgent:
    def __init__(self, idx):
        self.id = idx
        self.pos = np.random.rand(2) * FIELD_SIZE
        self.vel = (np.random.randn(2) * 1.3)
        self.history = [self.pos.copy()]
        self.is_anomaly = False
        self.suspicion = 0

    def update(self, neighbors):
        coh = np.mean(neighbors, axis=0) if len(neighbors) else self.pos
        sep = np.sum([self.pos - neighbor for neighbor in neighbors], axis=0) if len(neighbors) else 0
        sep_mag = np.linalg.norm(sep) + 1e-5
        sep_dir = sep / sep_mag if sep_mag != 0 else 0
        self.vel += (coh - self.pos)*0.03 + sep_dir*0.1 + (np.random.randn(2)*0.1)
        if self.is_anomaly and random.random() < 0.2:
            self.vel += np.random.randn(2)*6
        if self.is_anomaly and np.linalg.norm(self.vel) > 10:
            self.vel *= 0.3
        self.pos += self.vel
        self.pos = np.clip(self.pos, 0, FIELD_SIZE)
        self.history.append(self.pos.copy())
        if len(self.history) > 20:
            self.history.pop(0)

    def sample_state(self):
        return np.array([*self.pos, np.linalg.norm(self.vel), self.suspicion])

# --- Setup: Ensure you see anomalies and suspicion from frame 1 ---
agents = [SwarmAgent(i) for i in range(N_AGENTS)]
anomaly_indices = [0, 1, 2, 3, 4]
suspicious_index = 5

for i in anomaly_indices:
    agents[i].is_anomaly = True
agents[suspicious_index].suspicion = 2.9  # High suspicion agent

fig, ax = plt.subplots(figsize=(8,8))
scat = ax.scatter([a.pos[0] for a in agents], [a.pos[1] for a in agents],
                  c=['red' if a.is_anomaly else ('orange' if a.suspicion > 2 else 'blue') for a in agents],
                  s=[85 if a.suspicion > 1 else 45 for a in agents],
                  edgecolors='k')
ax.set_xlim(0, FIELD_SIZE)
ax.set_ylim(0, FIELD_SIZE)
plt.subplots_adjust(bottom=0.15)

inspect_ax = plt.axes([0.8, 0.01, 0.17, 0.05])
btn = Button(inspect_ax, 'Zoom on Suspect')
info_txt = ax.text(1, -7, '', fontsize=9, ha='right', va='top')

save_anom_history = []

def update_agents(t):
    # Randomly introduce new anomalies
    if random.random() < ANOMALY_PROB:
        idx = random.randint(0, N_AGENTS-1)
        agents[idx].is_anomaly = True
        save_anom_history.append((t, idx))
    for agent in agents:
        dists = [np.linalg.norm(agent.pos - other.pos) for other in agents if other is not agent]
        neighbors = [agents[i].pos for i in range(N_AGENTS) if agents[i] is not agent and dists[i] < 11]
        agent.update(neighbors)
    features = np.array([a.sample_state() for a in agents])
    embed2d = PCA(n_components=2).fit_transform(features)
    clusters = DBSCAN(eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES).fit_predict(embed2d)
    suspicion = np.zeros(len(agents))
    for c in set(clusters):
        if c == -1:
            idxs = np.where(clusters == c)[0]
            suspicion[idxs] += 1.5
    for idx, agent in enumerate(agents):
        agent.suspicion = max((agent.suspicion*0.7 + suspicion[idx]*0.3), agent.suspicion)
    xy = np.array([a.pos for a in agents])
    colrs = ['red' if a.is_anomaly else ('orange' if a.suspicion > 2 else 'blue') for a in agents]
    sizes = [85 if a.suspicion > 1 else 45 for a in agents]
    scat.set_offsets(xy)
    scat.set_color(colrs)
    scat.set_sizes(sizes)

    # Overlay: Always highlight the most suspicious agent (big orange dot)
    maxi = np.argmax([a.suspicion for a in agents])
    hx, hy = agents[maxi].pos
    # Remove previous overlays
    [l.remove() for l in ax.lines if hasattr(l, "_overlay")]
    overlay, = ax.plot([hx], [hy], 'o', color='orange', markersize=18, markeredgecolor='k', zorder=11)
    overlay._overlay = True

    info_txt.set_text(
        f'Time: {t} | Red=anomalies {sum([a.is_anomaly for a in agents])} | Orange=suspicious'
    )
    return scat, info_txt, overlay

def on_click(event):
    maxi = np.argmax([a.suspicion for a in agents])
    selected = agents[maxi]
    # Remove any old lines
    for obj in ax.findobj(match=plt.Line2D):
        if hasattr(obj, '_is_traj'):
            obj.remove()
    hxy = np.array(selected.history)
    # Always draw at least one big orange dot for agent's current position
    if hxy.shape[0] == 1 or np.allclose(hxy.std(axis=0), 0):
        dot, = ax.plot(hxy[-1,0], hxy[-1,1], 'o', color='orange', markersize=21, markeredgecolor='k', zorder=15)
        dot._is_traj = True
    else:
        traj_line, = ax.plot(hxy[:,0], hxy[:,1], color='orange', lw=2, alpha=0.8, zorder=14)
        traj_line._is_traj = True
    ax.set(title=f"Agent {selected.id} | Suspicion: {selected.suspicion:.2f}")
    plt.draw()

btn.on_clicked(on_click)

ani = animation.FuncAnimation(fig, update_agents, frames=TIMESTEPS,
                              blit=False, interval=100, repeat=False)
plt.title("Swarm Anomaly Explorer\nRed = anomaly, Orange = suspicious, Blue = normal", fontsize=14)
plt.show()

with open("anom_log.txt", "w") as f:
    for t, idx in save_anom_history:
        f.write(f"{t}, {idx}\n")
print("Simulation done. Anomaly log saved.")
