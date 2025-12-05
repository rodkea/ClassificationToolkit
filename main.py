from ordpy import ordinal_distribution
from entropys import shannon_entropy, normalized_shannon_entropy, renyi_entropy, normalized_renyi_entropy, tsallis_entropy, normalized_tsallis_entropy
import numpy as np

x = np.array([28, 18, 19, 12, 18, 17, 19, 20, 25, 14, 19, 4, 3, 28,
19, 22, 25, 18, 19, 12, 38, 18, 19, 12, 38, 18, 19, 12])

ord_dist_m3 = ordinal_distribution(x, return_missing=True, ordered=True)
ord_dist_m4 = ordinal_distribution(x, dx=4, return_missing=True, ordered=True)
sinusoidal = np.sin(2 * np.pi * np.linspace(0, 1, 500))
ord_sin = ordinal_distribution(sinusoidal, dx=4, return_missing=True, ordered=True)

withe_gauss = np.random.normal(loc=0.0, scale=1.0, size=500)
ord_gauss = ordinal_distribution(withe_gauss, dx=4, return_missing=True, ordered=True)
white_uniform = np.random.uniform(low=0.0, high=1.0, size=500)
ord_uniform = ordinal_distribution(white_uniform, dx=4, return_missing=True, ordered=True)


q = 0.5
qr = 1/3
print("\nENTROPIES\n")
print(f"Shannon m=3 {shannon_entropy(ord_dist_m3[1])}")
print(f"Normalized Shannon m=3 {normalized_shannon_entropy(ord_dist_m3[1])}")
print(f"Shannon m=4 {shannon_entropy(ord_dist_m4[1])}")
print(f"Normalized Shannon m=4 {normalized_shannon_entropy(ord_dist_m4[1])}")
print(f"Renyi m=3 {renyi_entropy(ord_dist_m3[1], q)}")
print(f"Normalized Renyi m=3 {normalized_renyi_entropy(ord_dist_m3[1], q)}")
print(f"Renyi m=4 {renyi_entropy(ord_dist_m4[1], q)}")
print(f"Normalized Renyi m=4 {normalized_renyi_entropy(ord_dist_m4[1], q)}")
print(f"Tsallis m=3 {tsallis_entropy(ord_dist_m3[1], q)}")
print(f"Normalized Tsallis m=3 {normalized_tsallis_entropy(ord_dist_m3[1], q)}")
print(f"Tsallis m=4 {tsallis_entropy(ord_dist_m4[1], q)}")
print(f"Normalized Tsallis m=4 {normalized_tsallis_entropy(ord_dist_m4[1], q)}")

print("\nSINUSOIDAL\n")
print(f"Normalized Shannon m=4 {normalized_shannon_entropy(ord_sin[1])}")
print(f"Normalized Renyi m=4 {normalized_renyi_entropy(ord_sin[1], qr)}")
print(f"Normalized Tsallis m=4 {normalized_tsallis_entropy(ord_sin[1], q)}")

print("\nUNIFORM WHITE NOISE\n")
print(f"Normalized Shannon m=4 {normalized_shannon_entropy(ord_uniform[1])}")
print(f"Normalized Renyi m=4 {normalized_renyi_entropy(ord_uniform[1], qr)}")
print(f"Normalized Tsallis m=4 {normalized_tsallis_entropy(ord_uniform[1], q)}")

print("\nGAUSSIAN WHITE NOISE\n")
print(f"Normalized Shannon m=4 {normalized_shannon_entropy(ord_gauss[1])}")
print(f"Normalized Renyi m=4 {normalized_renyi_entropy(ord_gauss[1], qr)}")
print(f"Normalized Tsallis m=4 {normalized_tsallis_entropy(ord_gauss[1], q)}")


