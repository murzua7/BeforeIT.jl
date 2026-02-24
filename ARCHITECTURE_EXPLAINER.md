# BeforeIT.jl — Complete Architecture Explainer

## Table of Contents

1. [Overview](#1-overview)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [Repository Structure](#3-repository-structure)
4. [Dependencies](#4-dependencies)
5. [The Type System and @object Macro](#5-the-type-system-and-object-macro)
6. [Agent Types and Hierarchy](#6-agent-types-and-hierarchy)
7. [The Model Container](#7-the-model-container)
8. [Initialisation Pipeline](#8-initialisation-pipeline)
9. [The Simulation Loop — step!()](#9-the-simulation-loop--step)
10. [Market Mechanisms](#10-market-mechanisms)
11. [Production Technology](#11-production-technology)
12. [Expectations and the Central Bank](#12-expectations-and-the-central-bank)
13. [Shocks](#13-shocks)
14. [Data Collection and Output](#14-data-collection-and-output)
15. [Calibration System](#15-calibration-system)
16. [CANVAS Model Extension](#16-canvas-model-extension)
17. [Extension Patterns](#17-extension-patterns)
18. [Automatic Differentiation Support](#18-automatic-differentiation-support)
19. [Performance Design](#19-performance-design)
20. [File-by-File Reference](#20-file-by-file-reference)
21. [How to Run](#21-how-to-run)

---

## 1. Overview

**BeforeIT.jl** (Behavioural agent-based European-level Forecasting, with an Iterative Technique) is a Julia implementation of a macroeconomic Agent-Based Model (ABM) developed by the Bank of Italy. It is based on the model described in:

> Poledna, S., Miess, M.G., Hommes, C., & Rabitsch, K. (2023). *Economic forecasting with an agent-based model.* European Economic Review, 151, 104306.

The model simulates an entire national economy with heterogeneous agents — firms, households (workers), a bank, a central bank, a government, and the rest of the world — interacting through credit, labour, and goods markets each quarter. It is notable for being the first ABM to match or exceed the forecasting accuracy of traditional DSGE and VAR models used by central banks.

**Key characteristics:**
- Quarterly time step representing one economic quarter
- Heterogeneous firms across 62 sectors (using NACE/Figaro classification)
- Leontief production with sector-specific productivities
- Endogenous expectations via AR(1) VAR estimation
- Three interconnected markets (credit, labour, goods)
- Full national accounting identities (GDP expenditure and income approaches)
- Pre-calibrated for Austria and Italy (2010Q1)

---

## 2. Theoretical Foundation

### Agents and Their Roles

| Agent | Count | Role |
|-------|-------|------|
| **Firms** | I (~624 for Austria) | Produce goods, hire workers, set prices, take loans, pay dividends |
| **Active Workers** | H_act (~4,118) | Supply labour, consume goods, invest in housing |
| **Inactive Workers** | H_inact (~4,130) | Receive social benefits, consume goods (retirees, unemployed not seeking) |
| **Bank** | 1 | Extends loans to firms, collects interest, maintains capital adequacy |
| **Central Bank** | 1 | Sets base interest rate via Taylor rule, manages equity |
| **Government** | J entities | Consumes goods, collects taxes, pays social benefits, issues debt |
| **Rest of the World** | L partners | Imports/exports goods, follows Euro Area macro dynamics |

### Production
Firms use a **Leontief production function** — output is the minimum of available labour, capital, and materials inputs, each scaled by sector-specific productivity parameters. This means all inputs must be present in fixed proportions; there is no substitution between inputs.

### Markets
Three search-and-matching markets clear each quarter:
1. **Credit market**: Firms bid for loans; the bank allocates subject to capital adequacy constraints
2. **Labour market**: Firms hire/fire workers to reach target employment; random matching
3. **Goods market**: Two stages — B2B intermediate goods, then retail consumer goods; weighted random matching based on price competitiveness and firm size

### National Accounting
The model satisfies standard GDP identities:
- **Expenditure**: GDP = Consumption + Government + Investment + Exports − Imports
- **Income**: GVA = Compensation of Employees + Operating Surplus + Taxes on Production

---

## 3. Repository Structure

```
BeforeIT.jl/
├── Project.toml                         # Package manifest and dependencies
├── main.jl                              # Standalone demo script
│
├── src/
│   ├── BeforeIT.jl                      # Root module — imports, exports, constants
│   ├── one_step.jl                      # step!() — single quarter simulation
│   ├── one_simulation.jl                # run!(), ensemblerun!(), ensemblerun()
│   ├── precompile.jl                    # Precompilation workload
│   │
│   ├── model_init/                      # Agent and model construction
│   │   ├── object_macro.jl              # @object macro for type inheritance
│   │   ├── agents.jl                    # All agent struct definitions
│   │   ├── init.jl                      # Model() constructor
│   │   ├── init_properties.jl           # Properties (calibration params)
│   │   ├── init_firms.jl                # Firms() constructor
│   │   ├── init_workers.jl              # Workers() constructor
│   │   ├── init_banks.jl                # Bank() + CentralBank() constructors
│   │   ├── init_government.jl           # Government() constructor
│   │   ├── init_rest_of_the_world.jl    # RestOfTheWorld() constructor
│   │   └── init_aggregates.jl           # Aggregates() constructor
│   │
│   ├── agent_actions/                   # Agent behaviour each quarter
│   │   ├── estimations.jl               # Expectation formation (VAR)
│   │   ├── central_bank.jl              # Taylor rule, CB equity
│   │   ├── firms.jl                     # Firm decisions (prices, output, employment)
│   │   ├── households.jl                # Household budgets and income
│   │   ├── government.jl                # Government fiscal policy
│   │   ├── rotw.jl                      # Rest of world trade dynamics
│   │   ├── bank.jl                      # Bank profits, rates, insolvency handling
│   │   └── aggregates.jl                # GDP and price indices
│   │
│   ├── markets/                         # Market clearing mechanisms
│   │   ├── search_and_matching_credit.jl    # Credit market
│   │   ├── search_and_matching_labour.jl    # Labour market
│   │   └── search_and_matching.jl           # Goods markets (B2B + retail)
│   │
│   ├── shocks/
│   │   └── shocks.jl                    # Shock types (interest rate, productivity, etc.)
│   │
│   ├── model_extensions/
│   │   └── init_CANVAS.jl               # CANVAS variant (demand-pull pricing)
│   │
│   └── utils/                           # Utilities and calibration
│       ├── data.jl                      # Data collection and DataVector
│       ├── calibration.jl               # Main calibration function
│       ├── estimate.jl                  # VAR and Taylor rule estimation
│       ├── nfvar3.jl                    # Reduced-form VAR (from Dynare)
│       ├── epsilon.jl                   # Correlated shock generation
│       ├── modify.jl                    # Agent-level add/delete/push!
│       ├── positive.jl                  # Numerical helpers (pos, neg, etc.)
│       ├── randpl.jl                    # Power-law random numbers
│       └── ... (additional utilities)
│
├── data/                                # Pre-calibrated data files (.jld2)
│   ├── austria/                         # Austria 2010Q1 params + initial conditions
│   ├── italy/                           # Italy 2010Q1 (params, ICs, simulations)
│   └── steady_state/                    # Steady-state variant
│
├── examples/                            # Usage examples
│   ├── basic_example.jl                 # Core usage walkthrough
│   ├── basic_inheritance.jl             # Type extension patterns
│   ├── single_agents.jl                 # Agent-level manipulation
│   ├── scenario_analysis_via_shock.jl   # Shock-based scenarios
│   ├── scenario_analysis_via_overload.jl # Method-overload scenarios
│   ├── CANVAS_extension.jl             # CANVAS model variant
│   ├── automatic_differentiation.jl    # AD support demo
│   └── ... (more examples)
│
├── test/                                # Test suite
│   ├── runtests.jl                      # Test runner
│   ├── accounting_identities.jl         # GDP identity checks
│   ├── deterministic/                   # Regression tests vs stored output
│   └── ... (unit tests by module)
│
├── ext/                                 # Weak-dependency extensions
│   ├── BeforeITPlots/                   # Plots.jl integration
│   └── BeforeITFormat/                  # Code formatting
│
└── docs/                                # Documentation source
```

---

## 4. Dependencies

| Package | Purpose |
|---------|---------|
| `CommonSolve` | Provides the `step!` interface convention |
| `Distributions` | Normal distribution for stochastic shocks |
| `JLD2` | Load/save calibration data (.jld2 binary format) |
| `LazyArrays` | `@~` macro for allocation-free broadcast |
| `LinearAlgebra` | SVD, Cholesky decomposition, matrix ops |
| `MacroTools` | AST manipulation for the `@object` macro |
| `PrecompileTools` | Reduce time-to-first-execution (TTFX) |
| `Preferences` | Configurable numeric precision (Float64/Float32) |
| `Random` | Random number generation |
| `StatsBase` | Statistical utilities |
| `Unrolled` | Type-stable iteration over struct fields |
| `WeightVectors` | O(1) weighted sampling for market matching |

**Optional extensions:**
- `Plots` + `StatsPlots` → enables `plot_data()` and `plot_data_vector()`
- `Runic` → code formatting

---

## 5. The Type System and @object Macro

BeforeIT uses a custom `@object` macro (defined in `src/model_init/object_macro.jl`) to implement **structural type inheritance** in Julia. Julia's native type system supports abstract type hierarchies but does not allow concrete types to inherit fields from other concrete types. The `@object` macro solves this by:

1. Parsing the struct definition with `MacroTools.@capture`
2. Looking up the parent type's fields from a global registry
3. Concatenating parent fields with new fields
4. Emitting a new struct decorated with `@kwdef`

**Example:**
```julia
# Define a base agent
Bit.@object mutable struct CentralBank(Object) <: AbstractCentralBank
    r_bar::Float64
    r_G::Float64
    # ... more fields
end

# Extend it for the CANVAS variant — inherits ALL CentralBank fields
Bit.@object mutable struct CentralBankCANVAS(Bit.CentralBank) <: Bit.AbstractCentralBank
    r_bar_series::Vector{Float64}  # NEW field added on top
end
```

This enables the extension pattern central to the library: users can create custom agent types that inherit all base fields and add new ones, then use Julia's multiple dispatch to override specific behaviours.

---

## 6. Agent Types and Hierarchy

All agent types form an abstract hierarchy rooted at `AbstractObject`:

```
AbstractObject
├── AbstractWorkers       → Workers
├── AbstractFirms         → Firms
├── AbstractBank          → Bank
├── AbstractCentralBank   → CentralBank
├── AbstractGovernment    → Government
├── AbstractRestOfTheWorld→ RestOfTheWorld
├── AbstractAggregates    → Aggregates
├── AbstractModel         → Model
├── AbstractData          → Data
└── AbstractProperties    → Properties
```

### Workers (Struct of Arrays)
Represent individual households. Each field is a `Vector` of length H (number of workers):
- `Y_h` — income
- `D_h` — bank deposits
- `K_h` — housing capital
- `w_h` — wage rate
- `O_h` — occupation (firm index if employed, 0 if unemployed, -1 if inactive)
- `C_d_h, I_d_h` — desired consumption and investment
- `C_h, I_h` — realised consumption and investment

Two separate instances exist: `w_act` (active workers who participate in the labour market) and `w_inact` (inactive/retired who receive social benefits).

### Firms (Struct of Arrays, ~47 fields)
The most complex agent type. Key field groups:
- **Productivity**: `alpha_bar_i` (labour), `beta_i` (materials), `kappa_i` (capital), `delta_i` (depreciation)
- **State**: `N_i` (employees), `Y_i` (output), `Q_i` (sales), `P_i` (price), `S_i` (inventories), `K_i` (capital), `M_i` (materials), `L_i` (loans), `D_i` (deposits), `Pi_i` (profits), `E_i` (equity)
- **Targets**: `N_d_i` (desired employment), `Q_s_i` (target output), `I_d_i` (desired investment), `DL_d_i` (desired new loans)
- **Firm-owner household fields**: `Y_h, C_d_h, I_d_h, C_h, I_h, K_h, D_h`

### Bank (Scalar struct)
A single representative bank:
- `E_k` — equity
- `Pi_k` — profits
- `D_k` — deposits (implicit in balance sheet)
- `r` — lending rate (= central bank rate + markup `mu`)

### Central Bank (Scalar struct)
- `r_bar` — policy rate
- `rho, r_star, pi_star, xi_pi, xi_gamma` — Taylor rule parameters
- `E_CB` — central bank equity

### Government (Mixed scalar/vector)
- `Y_G` — total revenue
- `C_G` — total consumption
- `L_G` — government debt
- `sb_inact, sb_other` — social benefit rates
- `C_d_j` — consumption by each of J government entities (vector)

### Rest of the World (Mixed scalar/vector)
- AR process parameters for Euro Area GDP and inflation
- AR process parameters for export demand and import supply
- `D_RoW` — net foreign position (deposits)
- `C_d_l, Y_m, Q_m, P_m` — trade partner-level vectors

### Aggregates (Growing time series)
- `Y` — GDP history (vector, grows each quarter)
- `pi_` — inflation history (vector, grows each quarter)
- Price indices: `P_bar` (overall), `P_bar_g` (by sector), `P_bar_HH` (consumer), `P_bar_CF` (capital formation)
- Expectations: `Y_e, gamma_e, pi_e`
- Shocks: `epsilon_Y_EA, epsilon_E, epsilon_I`
- `t` — time step counter

### Properties (Calibration parameters)
Holds all time-invariant model parameters:
- Economy size: `G` (sectors), `I` (firms), `H` (workers), `J` (gov entities), `L` (trade partners)
- Tax rates: `tau_INC, tau_FIRM, tau_VAT, tau_SIF, tau_SIW, tau_EXPORT, tau_CF, tau_G, tau_Y, tau_K`
- Behavioural: `psi` (consumption propensity), `psi_H` (housing propensity), `theta` (matching), `mu` (bank markup), `zeta` (capital adequacy), `zeta_LTV` (loan-to-value)
- Input-output matrices: `a_sg` (sector × sector), `b_CF_g, b_CFH_g, b_HH_g` (consumption/investment baskets)
- Covariance matrix: `C` (for correlated shock generation)

---

## 7. The Model Container

The `Model` struct is a parametric container holding all agents:

```julia
Model{W1<:AbstractWorkers, W2<:AbstractWorkers, F<:AbstractFirms,
      B<:AbstractBank, C<:AbstractCentralBank, G<:AbstractGovernment,
      R<:AbstractRestOfTheWorld, A<:AbstractAggregates, P, D}
```

Fields:
- `model.w_act` — active workers
- `model.w_inact` — inactive workers
- `model.firms` — firms
- `model.bank` — bank
- `model.cb` — central bank
- `model.gov` — government
- `model.rotw` — rest of the world
- `model.agg` — aggregates (macro state + expectations)
- `model.prop` — properties (parameters)
- `model.data` — collected data (time series)

The parametric design enables Julia's compiler to specialize all functions on the exact types of agents in the model, which is critical for performance — and also enables the extension pattern where custom agent types can be swapped in.

---

## 8. Initialisation Pipeline

When you call `Model(parameters, initial_conditions)`, the following sequence executes:

```
parameters (Dict)  ──┐
                     ├──► Properties(p, ic)
initial_conditions ──┘      │
                            ├──► Firms(p, ic)        → power-law firm sizes, sector allocation
                            ├──► Workers(p, ic)      → w_act (H_act) + w_inact (H_inact)
                            ├──► Bank(p, ic)         → initial equity, deposits
                            ├──► CentralBank(p, ic)  → Taylor rule params from estimation
                            ├──► Government(p, ic)   → fiscal params, initial debt
                            ├──► RestOfTheWorld(p,ic) → trade AR params
                            ├──► Aggregates(p, ic)   → initial GDP/inflation history
                            └──► Data()              → empty time series
                                    │
                                    ▼
                            Model(tuple of all agents)
                                    │
                            ├── Assign workers to firms (fill vacancies)
                            ├── Compute worker incomes from wages
                            ├── Initialise bank deposits from firm totals
                            ├── update_variables_with_totals!() → normalise K_h, D_h
                            └── collect_data!() → t=0 snapshot
```

**Firm size distribution**: Employment counts `N_i` are drawn from a power-law (Pareto) distribution via `randpl(I_s, 2.0, N_s)`, matching the empirical observation that firm sizes follow a heavy-tailed distribution.

---

## 9. The Simulation Loop — step!()

`step!(model; parallel=false, shock!=NoShock())` advances the economy by one quarter. It follows the `CommonSolve.step!` interface. The phases execute in strict order:

### Phase 0 — Insolvency Handling
```
finance_insolvent_firms!(model)
```
Identifies firms with `D_i < 0` AND `E_i < 0` (doubly insolvent). The bank recapitalises them: injects equity proportional to `zeta_b × K_i`, deducting from bank equity `E_k`.

### Phase 1 — Expectations and Macro Dynamics
```
set_growth_inflation_expectations!(model)   → gamma_e, pi_e, Y_e
set_epsilon!(model)                         → correlated shocks via Cholesky
set_growth_inflation_EA!(model)             → Euro Area GDP, inflation
set_central_bank_rate!(model)               → Taylor rule → r_bar
shock!(model)                               → apply any user-defined shock
set_bank_rate!(model)                       → r = r_bar + mu
```

### Phase 2 — Firm Decisions
```
set_firms_expectations_and_decisions!(model)
```
Each firm computes: target output `Q_s_i`, new price `P_i`, desired investment `I_d_i`, desired materials `DM_d_i`, target employment `N_d_i`, expected profits `Pi_e_i`, desired new loans `DL_d_i`.

### Phase 3 — Credit, Labour, Production
```
search_and_matching_credit!(model)          → actual loans granted
search_and_matching_labour!(model)          → hire/fire, update employment
set_firms_wages!(model)                     → wage determination
set_firms_production!(model)                → Leontief: Y_i = min(...)
update_workers_wages!(model)                → propagate to individual workers
```

### Phase 4 — Budget Setting
```
set_gov_social_benefits!(model)             → scale benefits by growth
set_bank_expected_profits!(model)           → Pi_e_k
set_households_budget_*!(model)             → C_d_h, I_d_h for all types
```

### Phase 5 — Government and Foreign Trade
```
set_gov_expenditure!(model)                 → government consumption C_G
set_rotw_import_export!(model)              → export demand, import supply
```

### Phase 6 — Goods Markets
```
search_and_matching!(model)                 → B2B + retail market clearing
```
This is the most computationally intensive phase. For each of the G sectors (parallelisable):
1. **Firms market**: Intermediate goods trade between firms
2. **Retail market**: Households, government, and foreign buyers purchase consumer goods

### Phase 7 — Accounting
```
Price indices → Inflation → Firm stocks (depreciation, inventory)
→ Profits (firms, bank, CB) → Equity updates
→ Incomes (all households) → Deposits (all agents)
→ Government revenues and debt → GDP recorded → t += 1
```

### Information Flow Diagram

```
[Previous Quarter State]
        │
        ▼
   ┌─────────────┐
   │ EXPECTATIONS │ ← VAR estimation on GDP/inflation history
   │              │ ← Correlated shocks (Cholesky decomposition)
   │              │ ← Euro Area dynamics (AR process)
   │              │ ← Taylor rule → policy rate
   └──────┬──────┘
          │
          ▼
   ┌─────────────┐
   │    FIRMS     │ → target output, prices, employment, loans
   │  DECISIONS   │
   └──────┬──────┘
          │
          ▼
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │   CREDIT    │───►│   LABOUR    │───►│ PRODUCTION  │
   │   MARKET    │    │   MARKET    │    │  (Leontief) │
   └─────────────┘    └─────────────┘    └──────┬──────┘
                                                │
                                                ▼
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │   BUDGETS   │───►│  GOV + ROW  │───►│    GOODS    │
   │ (all agents)│    │  DECISIONS  │    │   MARKETS   │
   └─────────────┘    └─────────────┘    └──────┬──────┘
                                                │
                                                ▼
                                         ┌─────────────┐
                                         │ ACCOUNTING  │
                                         │ prices, GDP │
                                         │ profits, eq │
                                         │ deposits    │
                                         └──────┬──────┘
                                                │
                                                ▼
                                    [New Quarter State]
```

---

## 10. Market Mechanisms

### Credit Market (`search_and_matching_credit.jl`)

A simple **rationing** mechanism:
1. Firms desiring loans (`DL_d_i > 0`) are shuffled randomly
2. Each firm receives the minimum of:
   - Its desired loan `DL_d_i`
   - LTV constraint: `zeta_LTV × K_e_i − L_e_i`
   - Bank capital constraint: `E_k / zeta − total_outstanding_loans`
3. Earlier-drawn firms get priority — this introduces realistic credit rationing

### Labour Market (`search_and_matching_labour.jl`)

1. Compute vacancies: `V_i = N_d_i − N_i` (positive = hiring, negative = firing)
2. **Firing**: Randomly select workers from firms with `V_i < 0`; set their `O_h = 0`
3. **Hiring**: Randomly match unemployed workers (`O_h == 0`) to firms with `V_i > 0`
4. The random ordering creates realistic frictional unemployment

### Goods Markets (`search_and_matching.jl`)

The most complex market, operating per-sector with two stages:

**Stage 1 — Firms Market (B2B):**
- Buyers: firms needing intermediate inputs (`DM_d_i`) and capital goods (`I_d_i`)
- Sellers: domestic firms + foreign importers in the same sector
- **Matching weights**: `exp(−2 × P_f)` (price competitiveness) + normalised supply size
- Two matching rounds: first from existing inventories, then from current production

**Stage 2 — Retail Market:**
- Buyers: all households + government entities + foreign export demand
- Sellers: same domestic firms + importers
- Same weighted random matching mechanism
- Demand shares determined by consumption baskets (`b_HH_g`, `b_CFH_g`, `c_E_g`, `c_G_g`)

The `WeightVectors.FixedSizeWeightVector` data structure enables O(1) weighted random sampling, making the matching process efficient even with thousands of agents.

---

## 11. Production Technology

Firms use a **Leontief production function**:

```
Y_i = min(Q_s_i,  N_i × alpha_i,  K_i × kappa_i,  M_i × beta_i)
```

Where:
- `Q_s_i` = target output (desired supply)
- `N_i × alpha_i` = labour capacity (employees × labour productivity)
- `K_i × kappa_i` = capital capacity (capital stock × capital productivity)
- `M_i × beta_i` = materials capacity (materials stock × materials productivity)

**Price setting** follows a cost-push model:

```
P_i_new = P_i × (1 + cost_push_inflation) × (1 + expected_inflation)
```

Cost-push inflation arises from changes in unit labour costs, materials costs, and capital depreciation costs relative to the firm's own price level.

---

## 12. Expectations and the Central Bank

### Expectation Formation (`estimations.jl`)

Agents form expectations using **adaptive AR(1) VAR estimation** on the growing history of GDP and inflation:

```
log(Y_e) = VAR_estimate(log(Y[1:T']))
gamma_e = Y_e / Y_last − 1        (expected growth)
pi_e = exp(VAR_estimate(pi_[1:T'])) − 1   (expected inflation)
```

The VAR estimator (`rfvar3.jl`) uses SVD decomposition for numerical stability, adapted from the Dynare econometrics library.

### Euro Area Dynamics

The rest of the world follows AR processes with correlated shocks:
```
Y_EA = exp(alpha × log(Y_EA) + beta + epsilon_Y_EA)
pi_EA = exp(alpha × log(1+pi_EA) + beta + epsilon_pi_EA) − 1
```

Shocks `epsilon_Y_EA, epsilon_E, epsilon_I` are jointly drawn from a multivariate Normal via Cholesky decomposition of the calibrated covariance matrix `C`.

### Taylor Rule (Central Bank)

```
r_bar = rho × r_bar_prev + (1−rho) × [r_star + pi_star + xi_pi×(pi_EA − pi_star) + xi_gamma×gamma_EA]
r_bar = max(0, r_bar)   # zero lower bound
```

Parameters `rho, r_star, xi_pi, xi_gamma, pi_star` are estimated from historical Euribor, inflation, and growth data during calibration.

---

## 13. Shocks

Shocks are implemented as **callable structs** (functors) applied between expectation formation and bank rate setting:

| Shock | Parameters | Effect |
|-------|-----------|--------|
| `NoShock()` | — | No-op (default) |
| `InterestRateShock(rate, T)` | rate, final_time | Fixes `r_bar = rate` for `t ≤ T` |
| `ProductivityShock(mult)` | multiplier | Permanently scales all `alpha_bar_i` |
| `ConsumptionShock(mult, T)` | multiplier, final_time | Temporarily scales `psi` for `t ≤ T` |

**Custom shocks** are created by defining any callable struct that acts on the model:

```julia
struct MyShock
    param::Float64
end
function (s::MyShock)(model)
    model.cb.r_bar = s.param
end
# Use: step!(model; shock! = MyShock(0.05))
```

---

## 14. Data Collection and Output

### Data Struct

`collect_data!(model)` is called after each `step!`. It records 26+ time series:

| Variable | Description |
|----------|-------------|
| `nominal_gdp`, `real_gdp` | Gross Domestic Product |
| `nominal_gva`, `real_gva` | Gross Value Added |
| `nominal_household_consumption`, `real_household_consumption` | Private consumption |
| `nominal_government_consumption`, `real_government_consumption` | Public consumption |
| `nominal_capitalformation`, `real_capitalformation` | Gross capital formation |
| `nominal_exports`, `real_exports` | Exports of goods |
| `nominal_imports`, `real_imports` | Imports of goods |
| `operating_surplus`, `compensation_employees` | Income components |
| `wages`, `taxes_production` | Wage bill, production taxes |
| `euribor` | Policy interest rate |
| `real_gdp_ea`, `gdp_deflator_growth_ea` | Euro Area indicators |
| `nominal_sector_gva`, `real_sector_gva` | Sector-level GVA (vectors) |

### DataVector

For ensemble runs, `DataVector` wraps multiple model data objects:

```julia
models = Bit.ensemblerun(model, T, n_sims)
dv = Bit.DataVector(models)
dv.real_gdp   # Matrix: rows = time, columns = replications
```

---

## 15. Calibration System

### Pre-loaded Datasets

Three calibrated economies are shipped with the package:

```julia
Bit.AUSTRIA2010Q1      # Austria, calibrated at 2010 Q1
Bit.ITALY2010Q1        # Italy, calibrated at 2010 Q1
Bit.STEADY_STATE2010Q1 # Zero-growth steady state
```

Each provides `.parameters` (Dict) and `.initial_conditions` (Dict).

### Calibration Pipeline (`calibration.jl`)

`get_params_and_initial_conditions(calibration_data, date; scale=0.001)` processes:

1. **Figaro input-output tables**: Intermediate consumption flows, household/government/investment/export shares by sector
2. **National accounts**: Wages, social contributions, corporate taxes, government debt, bank equity
3. **Euro Area time series**: Euribor, GDP deflator, real GDP for the Euro Area

Key steps:
- Derive sector productivities: `alpha_s = output/employees`, `beta_s = output/materials`, `kappa_s = output/capital`, `delta_s = depreciation/capital`
- Compute tax rates as national accounts ratios
- Estimate AR parameters for government consumption, exports, imports via VAR
- Estimate Taylor rule parameters from interest rate / inflation / growth history
- Scale agent counts by `scale` factor (e.g., 0.001 → model economy has ~1/1000 of real agents)

Output: `params` and `initial_conditions` dictionaries saved as `.jld2` files.

---

## 16. CANVAS Model Extension

The CANVAS variant (Hommes et al., 2025, *CANVAS: A Canadian Behavioral Agent-Based Model*) extends the base model with:

### 1. Demand-Pull Firm Pricing
Instead of pure cost-push pricing, firms respond to demand/supply imbalances:
- If supply < demand AND price > sector average → expand quantity instead of raising price
- If supply < demand AND price < sector average → raise price
- This creates more realistic price dynamics with quantity adjustment

### 2. Adaptive Taylor Rule Learning
Instead of fixed Taylor rule parameters, the central bank re-estimates them at each step from the growing time series of rates, inflation, and growth — modelling learning behaviour.

### Implementation
Uses the `@object` extension pattern:

```julia
Bit.@object mutable struct CentralBankCANVAS(Bit.CentralBank) <: Bit.AbstractCentralBank
    r_bar_series::Vector{Float64}  # tracks rate history for re-estimation
end

Bit.@object mutable struct FirmsCANVAS(Bit.Firms) <: Bit.AbstractFirms end

Bit.@object struct ModelCANVAS(Bit.Model) <: Bit.AbstractModel end

# Overloaded behaviours via multiple dispatch:
Bit.central_bank_rate(model::ModelCANVAS) = ... # adaptive estimation
Bit.firms_expectations_and_decisions(model::ModelCANVAS) = ... # demand-pull
```

---

## 17. Extension Patterns

BeforeIT provides three main patterns for customisation:

### Pattern 1: New Agent Types via @object

```julia
Bit.@object mutable struct NewCentralBank(Bit.CentralBank) <: Bit.AbstractCentralBank
    fixed_rate::Float64
end

Bit.@object struct NewModel(Bit.Model) <: Bit.AbstractModel end

# Override behaviour for the new model type
function Bit.central_bank_rate(model::NewModel)
    model.cb.r_bar = model.cb.fixed_rate
end
```

### Pattern 2: Custom Shocks

```julia
struct TariffShock
    tariff_rate::Float64
end
function (s::TariffShock)(model)
    model.rotw.P_m .*= (1 + s.tariff_rate)
end
# Use: Bit.run!(model, T; shock! = TariffShock(0.1))
```

### Pattern 3: Agent-Level Manipulation

```julia
# Access individual agents
agent = model.w_act[42]     # Agent handle
agent.Y_h                    # Read field
agent.Y_h = 50000.0         # Write field

# Dynamic population changes
Bit.delete!(model.firms, firm_id)
Bit.push!(model.firms, new_firm_fields)
```

---

## 18. Automatic Differentiation Support

`model_to_array(model)` flattens all numeric state into a `Float64` vector; `array_to_model(arr, model)` reconstructs from this vector. This enables gradient computation through the simulation:

```julia
using Mooncake
f(arr) = step_and_reduce!(arr, model)
gradient = Mooncake.gradient(f, Bit.model_to_array(model))
```

This is useful for sensitivity analysis, parameter estimation, and optimal policy design.

---

## 19. Performance Design

### Struct of Arrays (SoA)
All multi-agent types (Firms, Workers) use SoA layout — each field is a separate `Vector`. This maximises cache efficiency when iterating over a single field across all agents (the dominant access pattern).

### Multithreading
- Goods market inner loop (per sector g) is parallelised via `@maybe_threads`
- Ensemble runs parallelise across model replications
- `ReentrantLock` protects shared writes in the retail market

### Weighted Sampling
`WeightVectors.FixedSizeWeightVector` provides O(1) weighted random sampling with O(1) weight-zeroing, enabling efficient market matching.

### Lazy Arrays
`LazyArrays.@~` wraps broadcast expressions lazily to avoid intermediate array allocations.

### Precompilation
A `@compile_workload` block in `precompile.jl` runs `Model() + step!()` at package load time, reducing time-to-first-execution from ~30s to ~3s.

### Configurable Precision
`typeFloat` and `typeInt` can be changed globally at package load time via `Preferences.jl`:
```julia
using Preferences
set_preferences!("BeforeIT", "typeFloat" => "Float32")  # for faster computation
```

---

## 20. File-by-File Reference

### Core Simulation

| File | Key Functions | Purpose |
|------|---------------|---------|
| `src/BeforeIT.jl` | Module definition | Imports, exports, constants (`Bit`, `typeFloat`) |
| `src/one_step.jl` | `step!(model)` | Single quarter simulation (phases 0-7) |
| `src/one_simulation.jl` | `run!`, `ensemblerun!`, `ensemblerun` | Multi-quarter and ensemble runs |

### Model Initialisation (`src/model_init/`)

| File | Key Functions | Purpose |
|------|---------------|---------|
| `object_macro.jl` | `@object` | Type inheritance macro |
| `agents.jl` | All struct definitions | Agent types, Model, Data, Properties |
| `init.jl` | `Model(params, ic)` | Master constructor, worker assignment |
| `init_properties.jl` | `Properties(p, ic)` | Extract calibration parameters |
| `init_firms.jl` | `Firms(p, ic)` | Power-law sizes, sector params |
| `init_workers.jl` | `Workers(p, ic)` | Active + inactive workers |
| `init_banks.jl` | `Bank(p,ic)`, `CentralBank(p,ic)` | Financial sector init |
| `init_government.jl` | `Government(p, ic)` | Fiscal sector init |
| `init_rest_of_the_world.jl` | `RestOfTheWorld(p, ic)` | Trade sector init |
| `init_aggregates.jl` | `Aggregates(p, ic)` | Macro state + history init |

### Agent Actions (`src/agent_actions/`)

| File | Key Functions | Purpose |
|------|---------------|---------|
| `estimations.jl` | `set_growth_inflation_expectations!`, `set_epsilon!`, `set_growth_inflation_EA!` | Expectation formation |
| `central_bank.jl` | `set_central_bank_rate!`, `set_central_bank_equity!` | Monetary policy |
| `firms.jl` | `set_firms_expectations_and_decisions!`, `set_firms_production!`, `set_firms_wages!`, `set_firms_stocks!`, `set_firms_profits!`, `set_firms_equity!` | All firm behaviour |
| `households.jl` | `set_households_budget_*!`, `set_households_income_*!`, `set_households_deposits_*!` | Household behaviour |
| `government.jl` | `set_gov_expenditure!`, `set_gov_revenues!`, `set_gov_social_benefits!`, `set_gov_loans!` | Fiscal policy |
| `rotw.jl` | `set_rotw_import_export!`, `set_rotw_deposits!` | Foreign trade |
| `bank.jl` | `set_bank_rate!`, `set_bank_profits!`, `finance_insolvent_firms!` | Banking sector |
| `aggregates.jl` | `set_gross_domestic_product!`, `set_inflation_priceindex!` | GDP and prices |

### Markets (`src/markets/`)

| File | Key Functions | Purpose |
|------|---------------|---------|
| `search_and_matching_credit.jl` | `search_and_matching_credit!` | Credit rationing |
| `search_and_matching_labour.jl` | `search_and_matching_labour!` | Hire/fire matching |
| `search_and_matching.jl` | `search_and_matching!` | B2B + retail goods markets |

### Utilities (`src/utils/`)

| File | Key Functions | Purpose |
|------|---------------|---------|
| `data.jl` | `collect_data!`, `DataVector` | Time series recording |
| `calibration.jl` | `get_params_and_initial_conditions` | Calibrate from raw data |
| `estimate.jl` | `estimate_next_value`, `estimate_taylor_rule` | VAR estimation |
| `nfvar3.jl` | `rfvar3` | Reduced-form VAR (Dynare-derived) |
| `epsilon.jl` | `epsilon` | Cholesky-based correlated shocks |
| `modify.jl` | `Agent`, `delete!`, `push!`, `allids` | SoA agent manipulation |
| `diff_transform.jl` | `model_to_array`, `array_to_model` | AD flattening |
| `get_accounting_identities.jl` | `get_accounting_identities` | GDP identity verification |

---

## 21. How to Run

### Prerequisites
- Julia 1.9 or later (tested with 1.11)
- The repository cloned locally

### Basic Usage

```julia
# Activate the package environment
using Pkg
Pkg.activate("path/to/BeforeIT.jl")

# Import the package
import BeforeIT as Bit

# Load pre-calibrated parameters (Austria or Italy)
parameters = Bit.AUSTRIA2010Q1.parameters
initial_conditions = Bit.AUSTRIA2010Q1.initial_conditions

# Create the model
model = Bit.Model(parameters, initial_conditions)

# Run for 20 quarters (5 years)
T = 20
for t in 1:T
    Bit.step!(model)
    Bit.collect_data!(model)
end

# Access results
data = model.data
println(data.real_gdp)           # GDP time series
println(data.real_exports)       # Export time series
println(data.euribor)            # Interest rate time series
```

### Using run!() (equivalent shorthand)

```julia
model = Bit.Model(parameters, initial_conditions)
Bit.run!(model, 20)   # 20 quarters
data = model.data
```

### Ensemble Simulations (Monte Carlo)

```julia
model = Bit.Model(parameters, initial_conditions)
models = Bit.ensemblerun(model, 20, 100)   # 20 quarters, 100 replications

# Aggregate results
dv = Bit.DataVector(models)
gdp_matrix = dv.real_gdp   # rows = time, columns = replications
mean_gdp = mean(gdp_matrix, dims=2)
```

### Multithreaded Execution

Start Julia with threads: `julia --threads=auto`

```julia
# Per-step parallelism (goods markets)
Bit.run!(model, 20; parallel=true)

# Ensemble parallelism
models = Bit.ensemblerun(model, 20, 100; parallel=true)
```

### Applying Shocks

```julia
# Interest rate shock: fix rate at 5% for 8 quarters
shock = Bit.InterestRateShock(0.05, 8)
Bit.run!(model, 20; shock! = shock)

# Productivity shock: permanent 10% increase
shock = Bit.ProductivityShock(1.10)
Bit.run!(model, 20; shock! = shock)

# Consumption shock: 20% reduction for 4 quarters
shock = Bit.ConsumptionShock(0.80, 4)
Bit.run!(model, 20; shock! = shock)
```

### Plotting (requires Plots.jl)

```julia
using Plots, StatsPlots
Bit.plot_data(model.data)           # single run
Bit.plot_data_vector(dv)            # ensemble with confidence bands
```

### Running the Test Suite

```bash
cd BeforeIT.jl
julia --project=. -e "using Pkg; Pkg.test()"
```

### Using the CANVAS Variant

```julia
parameters = Bit.AUSTRIA2010Q1.parameters
initial_conditions = Bit.AUSTRIA2010Q1.initial_conditions
model = Bit.ModelCANVAS(parameters, initial_conditions)
Bit.run!(model, 20)
```

### Custom Calibration

```julia
using Dates
cal_data = Bit.ITALY_CALIBRATION
params, ic = Bit.get_params_and_initial_conditions(cal_data, Date(2010, 1, 1); scale=0.001)
model = Bit.Model(params, ic)
```

---

## Appendix: GDP Accounting Identity Verification

The model verifies at each step that standard national accounting identities hold:

**Expenditure approach:**
```
GDP ≈ C_households + C_government + I_gross + (Exports − Imports)
```

**Income approach:**
```
GVA ≈ Compensation_of_employees + Operating_surplus + Taxes_on_production
```

These identities can be checked programmatically:
```julia
identities = Bit.get_accounting_identities(model)
# Returns expenditure-side and income-side GDP breakdowns
```

---

*This document was generated from a comprehensive analysis of the BeforeIT.jl source code (v0.5.0). For the latest information, consult the [official documentation](https://bancaditalia.github.io/BeforeIT.jl/) and the [GitHub repository](https://github.com/bancaditalia/BeforeIT.jl).*
