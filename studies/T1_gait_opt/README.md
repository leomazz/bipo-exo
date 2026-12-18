# T1 — Otimização de marcha periódica (HZD) para A, B e C

Configurações: **A** BIPO sozinho, **B** BIPO + exo passivo (torque zero), **C** BIPO + exo ativo (mesmas restrições virtuais no modelo do exo).
Objetivo: minimizar o trabalho positivo das juntas humanas por metro (W+/m), com T = 0.30 s e L = 0.09 m.

## Método (`gait.py`, `optimize.py`)

- **Restrições virtuais.** Bézier de grau 5, h_d(s), com s = (θ+ − q1)/(θ+ − θ−) (Westervelt, cap. 6). A invariância ao impacto vale por construção:
  - α5 = q_a(θ−), e θ+ e α0 vêm do mapa de rótulos;
  - α1 vem da direção da velocidade pós-impacto;
  - o humano fica sobre a superfície da dinâmica zero.
- **Variáveis.** α1..α4 (4×4), θ− e dθ+, mais o estado do exo em B/C (qe − qh, dqe, oe − oh: 12 variáveis).
- **Restrições de igualdade.** Pé no chão em L, periodicidade de dθ+, T = 0.30 s e periodicidade do estado do exo.
- **Restrições de desigualdade.** Altura livre do pé (≥ 5 mm·sin(πs)), |τ| ≤ 11.3 N m (humano, e também exo em C), Fy ≥ 2 N, atrito μ = 0.6, impulso de impacto no cone de atrito e pé do exo a no máximo 3 mm abaixo do chão (B/C).
- **Otimização.**
  1. Fase de factibilidade com `least_squares`.
  2. SLSQP em caixas móveis tipo região de confiança. O Jacobiano é calculado por diferenças finitas em paralelo (4 processos).
  3. Polimento da periodicidade do estado completo.
  - B e C partem da solução de A, com o estado do exo obtido de uma caminhada curta.
- **Validação.** 30 passos a partir da solução. O ciclo-limite é aceito se a variação pico a pico do período for < 1e-4 s.
- Uma avaliação que gera NaN ou passa de 90 s é abortada e tratada como falha. Na primeira execução de A, duas dessas avaliações travaram o LSODA por 45 a 200 min.

## Resultados

Tabela completa: `out/summary.csv`. Figuras: `out/human_torques.png` e `out/cuff_forces.png`.

| cfg | W+/m humano [J/m] | CoT humano | W+/m exo [J/m] | E elétrica humano [J/m] | pico τ humano [N m] | pico \|F\| braçadeiras [N] | periodicidade / ptp 30 passos | tempo |
|---|---|---|---|---|---|---|---|---|
| A | **17.85** (chute 36.6) | 0.307 | — | 5481 | 1.9–4.6 | — | 2.4e-10 / 5.2e-10 s | 4.5 h* |
| B | **23.92** (+34%) | 0.411 | 0 | 9341 (+70%) | 2.8–5.5 | 6.4–14.8 (sapato 14.8, pelve 11.4) | 1.1e-09 / 2.6e-09 s | 3.2 h |
| C | **18.43** (+3%) | 0.317 | 8.99 | 5572 (+2%) | 2.2–4.7 | 0.4–1.1 | 1.3e-09 / 6.1e-09 s | 1.6 h |

\* incluindo as duas avaliações travadas (antes da proteção de 90 s).

Todos os casos têm T = 0.300 s, L = 0.090 m, ciclo-limite OK e restrições satisfeitas (viol < 5e-9).

- **B, exo passivo.** O humano carrega a massa do exo (~1.4 kg, provisória) pelas braçadeiras: +34% de trabalho positivo e +70% de energia elétrica, que cresce com τ² por ser quase toda Joule.
- **C, exo ativo.** O exo segue as mesmas restrições virtuais com seu próprio modelo e compensa o próprio peso. O humano volta a ~3% de A e as forças nas braçadeiras caem cerca de 10×.
  - O exo gasta 9 J/m de trabalho positivo, com torques ≤ 1.5 N m.
  - O C atual não *assiste* o humano: só se "auto-transporta". Uma lei com assistência explícita (por exemplo, uma fração de τ_h) seria o próximo passo.
- **Paradas do SLSQP.** O SLSQP parou por estagnação: as últimas rodadas foram rejeitadas com caixas de 0.001 a 0.004, com ganhos restantes de menos de 1%.

## D — exo assistivo por controle de força nas braçadeiras (`D25`, `D50`)

Em C as braçadeiras quase não transmitem força, então não há assistência. Em D:
- O exo compensa a própria dinâmica (C + G + atrito) e regula o torque que entrega ao humano pelas braçadeiras para β·τ_h0, onde τ_h0 é o torque humano sem assistência.
- Lei de controle: τ_e = h_e + β·τ_h0 + K_F(β·τ_h0 − τ_cuff), com K_F = 5.
- Um PD fraco de alinhamento em qe − qh (20 N m/rad, 1 N m s/rad) é necessário: a braçadeira da pelve é pontual e não transmite momento, então sem ele a pelve leve do exo gira livremente e satura os motores.
- O humano continua medindo e cancelando Qc. Por isso a força que ajuda aparece como redução do torque humano.

Teste com a marcha de C (sem otimizar):

| | W+/m humano [J/m] | W+/m exo [J/m] | erro RMS de força / comando |
|---|---|---|---|
| D0 | 18.56 | 8.8 | — |
| D25 | 14.16 | 14.6 | ~15% |
| D50 | 9.76 | 21.9 | ~15% |

O erro de força é maior só nos ~6 ms após o impacto, enquanto a deflexão se forma. D25 e D50 são otimizados por `studies/run_D.sh` e entram em `out/summary.csv`.

## Como rodar

```
.venv/Scripts/python studies/T1_gait_opt/optimize.py A B C
.venv/Scripts/python studies/T1_gait_opt/summary.py
```
Os parâmetros do exo são placeholders (`exo_params_default`): rode B e C novamente com a tabela real (ver T5).
