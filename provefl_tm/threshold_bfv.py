"""K-out-of-K threshold BFV (OpenFHE multiparty), one key share per server.

* Key generation: server 0 runs KeyGen, every next server runs
  MultipartyKeyGen on the previous public key; the last public key is the
  joint public key pk. No server ever holds the full secret key.
* Threshold decryption: every server produces a partial decryption with its
  own share (Lead for server 0, Main for the rest); the partials are fused.
"""
import openfhe as ofhe


class ThresholdBFV:
    def __init__(self, num_servers: int, plaintext_modulus: int):
        params = ofhe.CCParamsBFVRNS()
        params.SetPlaintextModulus(plaintext_modulus)
        params.SetMultiplicativeDepth(1)          # only ct*plaintext multiplication is used
        params.SetSecurityLevel(ofhe.SecurityLevel.HEStd_128_classic)
        params.SetMultipartyMode(ofhe.MultipartyMode.FIXED_NOISE_MULTIPARTY)
        cc = ofhe.GenCryptoContext(params)
        for feat in (ofhe.PKESchemeFeature.PKE, ofhe.PKESchemeFeature.KEYSWITCH,
                     ofhe.PKESchemeFeature.LEVELEDSHE, ofhe.PKESchemeFeature.MULTIPARTY):
            cc.Enable(feat)
        self.cc = cc
        self.num_servers = num_servers
        self.slots = cc.GetRingDimension()

        # ---- distributed key generation (slide 5 "Setup") ----
        kp = cc.KeyGen()
        self._secret_shares = [kp.secretKey]       # share k lives at server k
        for _ in range(1, num_servers):
            kp = cc.MultipartyKeyGen(kp.publicKey)
            self._secret_shares.append(kp.secretKey)
        self.pk = kp.publicKey

        # serialized sizes, for the communication accounting
        self.pk_bytes = len(ofhe.Serialize(self.pk, ofhe.BINARY))
        probe = self.encrypt([0])
        self.ct_bytes = len(ofhe.Serialize(probe, ofhe.BINARY))
        self.partial_bytes = len(ofhe.Serialize(self.partial_decrypt(1 % num_servers, probe), ofhe.BINARY))

    # ---------------- encryption / homomorphic ops ----------------
    def encrypt(self, values):
        values = [int(v) for v in values]
        if len(values) > self.slots:
            raise ValueError("chunk larger than the number of BFV slots")
        return self.cc.Encrypt(self.pk, self.cc.MakePackedPlaintext(values))

    def sub(self, a, b):
        return self.cc.EvalSub(a, b)

    def add(self, a, b):
        return self.cc.EvalAdd(a, b)

    def mul_plain(self, ct, values):
        return self.cc.EvalMult(ct, self.cc.MakePackedPlaintext([int(v) for v in values]))

    @staticmethod
    def same_ciphertext(a, b) -> bool:
        """Byte-level ciphertext equality (slide 18: compare encrypted computations directly)."""
        return ofhe.Serialize(a, ofhe.BINARY) == ofhe.Serialize(b, ofhe.BINARY)

    # ---------------- threshold decryption ----------------
    def partial_decrypt(self, server_id: int, ct):
        sk = self._secret_shares[server_id]
        if server_id == 0:
            return self.cc.MultipartyDecryptLead([ct], sk)[0]
        return self.cc.MultipartyDecryptMain([ct], sk)[0]

    def threshold_decrypt(self, ct, length: int):
        partials = [self.partial_decrypt(k, ct) for k in range(self.num_servers)]
        pt = self.cc.MultipartyDecryptFusion(partials)
        pt.SetLength(length)
        return [int(v) for v in pt.GetPackedValue()]   # centred in (-t/2, t/2]
