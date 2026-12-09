"""Encryption-commitment consistency proofs (slide 12 step 3, slide 13 step 3).

NOT IMPLEMENTED YET - to be added later.

The plan is the zero-knowledge LogProof with DLP linkage from slides 7-10
(del Pino-Lyubashevsky-Seiler proof, extended with modified binary
generators). It will prove, without decrypting anything, that
  * a client's ciphertext c_(i,k) = Enc(u_(i,I_k)) and its commitments
    h_(i,l) = g^(u_(i,l)) hold the same u (client registration), and
  * a server's E_beta = Enc(beta) and B = g^beta hold the same beta
    (server preprocessing).

Until then the protocol accepts every client ciphertext and every mask
without this check. Consequence: a client whose ciphertext does not match
its commitment is not rejected at registration; the aggregate DLP check
(phase 4) then fails for every pair involving that client while the
second-level check blames no server, and the round aborts (the slide 6
denial-of-service). The planned proof removes that.
"""
