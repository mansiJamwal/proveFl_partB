"""DLP commitments h = g^u in a 2048-bit safe-prime group (RFC 3526, group 14).

Slide 5: the servers jointly create the generator g = g0^r, so no single
server knows log_{g0}(g). Here every server k multiplies the exponent by its
own secret r_k in turn: g = g0^(r_1 * r_2 * ... * r_K).
"""
import secrets

try:
    import gmpy2

    def _pow(b, e, m):
        return int(gmpy2.powmod(b, e, m))   # handles negative e via inverse
except ImportError:  # pure-Python fallback (slower)
    gmpy2 = None

    def _pow(b, e, m):
        return pow(b, e, m)

P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A0879"
    "8E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B"
    "0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA4836"
    "1C55D39A69163FA8FD24CF5F83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804"
    "F1746C08CA18217C32905E462E36CE3BE39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6"
    "955817183995497CEA956AE515D2261898FA051015728E5A8AACAA68FFFFFFFFFFFFFFFF", 16)
Q = (P - 1) // 2          # prime order of the subgroup of squares
G0 = 4                    # a square, so it generates the order-Q subgroup


def joint_generator(num_servers: int) -> int:
    """g = g0^(r_1...r_K): each server raises the running generator to its secret r_k."""
    g = G0
    for _ in range(num_servers):
        r_k = secrets.randbelow(Q - 2) + 2
        g = _pow(g, r_k, P)
    return g


class Group:
    def __init__(self, g: int):
        self.g = g
        self.p = P

    def commit(self, x: int) -> int:
        """h = g^x (x may be negative)."""
        return _pow(self.g, int(x), P)

    def pow(self, a: int, e: int) -> int:
        return _pow(a, int(e), P)

    def mul(self, a: int, b: int) -> int:
        return (a * b) % P

    def inv(self, a: int) -> int:
        return _pow(a, -1, P)

    def prod(self, values) -> int:
        acc = 1
        for v in values:
            acc = (acc * v) % P
        return acc
