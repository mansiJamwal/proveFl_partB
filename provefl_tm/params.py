"""All protocol parameters in one place."""
from dataclasses import dataclass


@dataclass
class Params:
    num_servers: int = 5          # K (= m) aggregation servers
    f: int = 2                    # values trimmed from EACH side per coordinate
    num_coords: int = 64          # d; use 0 for "all coordinates in the file"
    scale_bits: int = 20          # fixed-point scale: u_int = round(u * 2^scale_bits)
    mask_bits: int = 36           # each server mask share beta_k is uniform in [-2^mask_bits, 2^mask_bits]
    # BFV plaintext modulus: 50-bit prime, t = 1 (mod 2^17) so packing works for ring dim <= 65536.
    # Must satisfy |Delta + sum_k beta_k| < t/2 and |sum_i s_i u_i| < t/2.
    # (Tested: with OpenFHE's default parameters, 5-party threshold decryption is
    #  correct up to ~50-bit t at depth 1; 54-bit and larger t decrypt incorrectly.)
    plaintext_modulus: int = 1125899908022273
    pair_block: int = 16          # pairs processed together (bounds memory: ~400 KB per ciphertext)
    seed: int = 42

    def check(self, n_clients: int, max_abs_uint: int) -> None:
        if not (0 <= 2 * self.f < n_clients):
            raise ValueError(f"need 2f < n (f={self.f}, n={n_clients})")
        half_t = self.plaintext_modulus // 2
        worst_masked = 2 * max_abs_uint + self.num_servers * (1 << self.mask_bits)
        worst_sum = n_clients * max_abs_uint
        if max(worst_masked, worst_sum) >= half_t:
            raise ValueError(
                "plaintext modulus too small for these values: "
                f"masked={worst_masked}, sum={worst_sum}, t/2={half_t}. "
                "Lower --scale-bits or mask_bits.")
