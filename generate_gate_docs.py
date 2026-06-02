import os
import time
from src.logger import get_logger
from src.document_processor import process_uploaded_file, clean_temp_dir
from src.vector_store import add_documents, get_document_count, get_indexed_files

logger = get_logger("gate_generator")

# Target output directory
GATE_DOCS_DIR = os.path.join(os.getcwd(), "gate_exam_docs")

# 50 Document Contents (GATE Exam specific details)
gate_docs_data = [
    # General Info & Syllabus
    (
        "gate_01_overview.txt",
        "GATE Exam Overview & Eligibility:\n"
        "The Graduate Aptitude Test in Engineering (GATE) is a national-level examination administered jointly by the IISc and seven IITs.\n"
        "It evaluates candidates' comprehensive understanding of undergraduate subjects in engineering and science.\n"
        "Eligibility: Students in their 3rd or higher year of any undergraduate degree or who have already completed any government-approved degree in Engineering, Technology, Architecture, Science, Commerce, or Arts are eligible to apply.\n"
        "Scores are valid for three years from the date of announcement of results.\n"
        "GATE scorecard is utilized for admissions to post-graduate programs (M.Tech, Ph.D.) and recruitment by Public Sector Undertakings (PSUs) such as ONGC, IOCL, HPCL, and BARC."
    ),
    (
        "gate_02_cs_syllabus.txt",
        "GATE Computer Science (CS) Syllabus & Weightage:\n"
        "The GATE CS exam consists of three sections: General Aptitude (15 marks), Engineering Mathematics (13 marks), and Core Subject Technical Section (72 marks).\n"
        "Total marks: 100, consisting of 65 questions to be answered in 3 hours.\n"
        "Key Subject areas and typical weightage in GATE CS:\n"
        "1. Data Structures & Algorithms: 12-15 marks\n"
        "2. Theory of Computation & Compiler Design: 10-12 marks\n"
        "3. Computer Networks: 8-10 marks\n"
        "4. Operating Systems: 8-10 marks\n"
        "5. Databases (DBMS): 6-8 marks\n"
        "6. Digital Logic & Computer Organization (COA): 10-12 marks\n"
        "7. Discrete Mathematics & Linear Algebra: 10-12 marks."
    ),
    (
        "gate_03_ec_syllabus.txt",
        "GATE Electronics & Communication (EC) Syllabus:\n"
        "Core Technical Sections in GATE EC include:\n"
        "1. Networks, Signals and Systems: Network solution methods, continuous and discrete-time signals, LTI systems, Fourier, Laplace and Z-transforms.\n"
        "2. Electronic Devices: Energy bands in silicon, carrier transport, P-N junction, Zener diode, BJT, MOS capacitor, MOSFET, LED, photodiode, and solar cell.\n"
        "3. Analog Circuits: Diode circuits, amplifer models, BJT and MOSFET amplifiers, operational amplifiers (Op-Amps) and applications, active filters, sinusoidal oscillators.\n"
        "4. Digital Circuits: Number systems, logic gates, minimization, sequential circuits (latches, flip-flops, counters, shift registers), ADCs and DACs.\n"
        "5. Control Systems: Basic control system components, transfer function, block diagram, signal flow graph, transient response, Routh-Hurwitz, Nyquist, Bode plots, state-space model.\n"
        "6. Communications: Random processes, analog communications (AM, FM), digital communications (PCM, DPCM, ASK, FSK, PSK), information theory.\n"
        "7. Electromagnetics: Maxwell's equations, plane waves, transmission lines, waveguides, antennas."
    ),
    (
        "gate_04_me_syllabus.txt",
        "GATE Mechanical Engineering (ME) Syllabus:\n"
        "The GATE ME syllabus technical sections are categorized into three major streams:\n"
        "1. Applied Mechanics and Design: Engineering Mechanics, Mechanics of Materials (Strength of Materials), Theory of Machines (Kinematics and Dynamics), Vibrations, and Machine Design.\n"
        "2. Fluid Mechanics and Thermal Sciences: Fluid Mechanics, Thermodynamics, Steam Tables, Rankine & Otto Cycles, Heat Transfer (conduction, convection, radiation), and Refrigeration & Air Conditioning.\n"
        "3. Materials, Manufacturing and Industrial Engineering: Engineering Materials, Metal Casting, Forming, Joining (welding), Machining and Machine Tool Operations, Metrology and Inspection, Computer Integrated Manufacturing (CIM), Production Planning and Control (PPC), Inventory Control, and Operations Research (Linear Programming, Transportation, Queuing)."
    ),
    (
        "gate_05_ee_syllabus.txt",
        "GATE Electrical Engineering (EE) Syllabus:\n"
        "Technical Technical subjects in GATE EE are:\n"
        "1. Electric Circuits: Network theorems, transient response, steady-state sinusoidal analysis, three-phase circuits, two-port networks, state equations.\n"
        "2. Electromagnetic Fields: Coulomb's Law, Electric Field Intensity, Gauss's Law, Biot-Savart's Law, Ampere's Law, Faraday's Law, Maxwell's equations.\n"
        "3. Signals & Systems: Representation of continuous and discrete-time signals, LTI systems, Fourier Series and Transform, Laplace Transform, Z-Transform.\n"
        "4. Electrical Machines: Single phase transformer, three phase transformers, auto-transformer, DC machines (generators and motors), induction machines, synchronous machines.\n"
        "5. Power Systems: Basic power generation concepts, transmission line models, performance of lines, cable performance, bus attenuation, Gauss-Seidel and Newton-Raphson load flow methods, symmetrical and unsymmetrical fault analysis, protection relays and circuit breakers.\n"
        "6. Control Systems: Mathematical modeling, feedback principles, transient and steady-state analysis, Bode, Root Loci and Nyquist stability, state variable representation.\n"
        "7. Electrical and Electronic Measurements: Bridges, potentiometers, moving coil, moving iron, dynamometer and induction type instruments, digital voltmeters, oscilloscopes.\n"
        "8. Analog and Digital Electronics: Operational amplifiers, combinational and sequential logic circuits, multiplexers, Schmitt trigger, A/D and D/A converters.\n"
        "9. Power Electronics: Characteristics of semiconductor devices (diode, SCR, MOSFET, IGBT), phase-controlled rectifiers, DC-to-DC converters (choppers), inverters."
    ),
    
    # Computer Science technical subjects
    (
        "gate_06_cs_toc.txt",
        "Theory of Computation: Finite Automata & Regular Languages (GATE CS):\n"
        "A Finite Automaton (FA) is represented as a 5-tuple (Q, Sigma, delta, q0, F).\n"
        "Regular languages are recognized by Finite Automata (DFA, NFA, epsilon-NFA) and represented using Regular Expressions.\n"
        "DFA vs NFA: DFAs have unique transitions for every input symbol. NFAs can have zero, one, or multiple transitions, including epsilon transitions. DFA and NFA have equal expressive power; any NFA can be converted to an equivalent DFA, although the number of states in the DFA can be exponentially larger (up to 2^n states, where n is the number of NFA states).\n"
        "Pumping Lemma for Regular Languages: Used to prove a language is NOT regular. It states that if a language L is regular, there exists a pumping length p such that any string s in L with |s| >= p can be split into s = xyz satisfying:\n"
        "1. |xy| <= p\n"
        "2. |y| > 0\n"
        "3. x(y^i)z is in L for all i >= 0."
    ),
    (
        "gate_07_cs_compiler.txt",
        "Compiler Design: Lexical Analysis & Parsing (GATE CS):\n"
        "The compilation process consists of phases: Lexical Analysis, Syntax Analysis (Parsing), Semantic Analysis, Intermediate Code Generation (ICG), Code Optimization, and Code Generation.\n"
        "Lexical Analyzer: Converts source code character streams into Tokens. It is implemented using regular expressions and finite automata.\n"
        "Parsers (Syntax Analyzer): Constructs Parse Trees from token streams based on Context-Free Grammars (CFG).\n"
        "Parsers are divided into:\n"
        "1. Top-Down Parsers: LL(1), Recursive Descent Parser. LL(1) uses a parser table. A grammar cannot be LL(1) if it has left-recursion or ambiguity.\n"
        "2. Bottom-Up Parsers: LR(0), SLR(1), LALR(1), CLR(1). Expressive power order: LR(0) < SLR(1) < LALR(1) < CLR(1). CLR(1) uses lookaheads and has the largest parse table sizes."
    ),
    (
        "gate_08_cs_algorithms.txt",
        "Algorithms: Divide & Conquer, Dynamic Programming (GATE CS):\n"
        "Algorithm Time Complexities are modeled using asymptotic notations: Big-O (upper bound), Omega (lower bound), and Theta (tight bound).\n"
        "Divide and Conquer: Breaks a problem into subproblems, solves them recursively, and combines solutions. Examples: Merge Sort (O(n log n)), Quick Sort (O(n^2) worst case, O(n log n) average case), Binary Search (O(log n)).\n"
        "Recurrence Relations: Solved using Master Theorem: T(n) = a*T(n/b) + f(n).\n"
        "Dynamic Programming: Solves problems by combining solutions to overlapping subproblems. Relies on Optimal Substructure and Overlapping Subproblems. Examples: Matrix Chain Multiplication, Longest Common Subsequence (LCS), 0/1 Knapsack (O(nW) pseudo-polynomial time), Bellman-Ford shortest paths."
    ),
    (
        "gate_09_cs_datastructures.txt",
        "Data Structures: Trees, Graphs, and Hash Tables (GATE CS):\n"
        "Binary Search Tree (BST): A binary tree where the left subtree contains nodes with keys less than the parent, and the right contains keys greater. Inorder traversal of a BST yields keys in sorted ascending order.\n"
        "AVL Trees: A self-balancing BST where the height difference (balance factor) between left and right subtrees is at most 1. Re-balancing is done using Rotations (LL, RR, LR, RL).\n"
        "Binary Heaps: A complete binary tree satisfying the Heap Property. Max-heap: Parent value is greater than or equal to children. Insertion and Deletion take O(log n) time. Heapify takes O(n) time.\n"
        "Graphs: Represented via Adjacency Matrix (O(V^2) space) or Adjacency List (O(V + E) space). Traversals: Breadth-First Search (BFS) uses a Queue, Depth-First Search (DFS) uses a Stack. Both run in O(V + E) time."
    ),
    (
        "gate_10_cs_dbms.txt",
        "Databases: Normalization & SQL Queries (GATE CS):\n"
        "Database Normalization: Minimizes redundancy and dependency anomalies in tables. Defined by normal forms:\n"
        "1. 1NF: All attributes contain atomic values.\n"
        "2. 2NF: In 1NF and no partial dependencies (no non-prime attribute depends on a proper subset of any candidate key).\n"
        "3. 3NF: In 2NF and no transitive dependencies (for every FD X -> A, either X is a superkey or A is a prime attribute).\n"
        "4. BCNF: For every FD X -> A, X must be a superkey.\n"
        "Relational Algebra Operators: Selection (sigma), Projection (pi), Cartesian Product (cross), Join (bowtie), Division (slash).\n"
        "ACID Properties: Atomicity (ensured by Recovery Manager), Consistency, Isolation (ensured by Concurrency Control), Durability."
    ),
    (
        "gate_11_cs_os.txt",
        "Operating Systems: Process Scheduling & Deadlocks (GATE CS):\n"
        "CPU Scheduling Algorithms: First-Come First-Served (FCFS), Shortest Job First (SJF) (provably optimal for minimizing average waiting time), Round Robin (RR) (uses time slices/quantums), Priority Scheduling.\n"
        "Semaphores: An integer variable accessed via wait() and signal() atomic operations to manage synchronization. Binary semaphore takes values 0 and 1; counting semaphore takes any integer values.\n"
        "Deadlocks: Occur when processes are locked waiting for resources held by each other. Four necessary conditions:\n"
        "1. Mutual Exclusion\n"
        "2. Hold and Wait\n"
        "3. No Preemption\n"
        "4. Circular Wait.\n"
        "Deadlock Prevention eliminates one of the conditions. Deadlock Avoidance uses Banker's Algorithm (checks if allocating a resource leads to a safe sequence)."
    ),
    (
        "gate_12_cs_networks.txt",
        "Computer Networks: TCP/IP & IP Addressing (GATE CS):\n"
        "OSI Reference Model: Physical, Data Link (framing, error control, MAC), Network (routing, IP), Transport (end-to-end, TCP, UDP), Session, Presentation, Application.\n"
        "IP Addressing (IPv4): 32-bit addresses divided into classes:\n"
        "Class A: 0.0.0.0 to 127.255.255.255 (Subnet mask 255.0.0.0)\n"
        "Class B: 128.0.0.0 to 191.255.255.255 (Subnet mask 255.255.0.0)\n"
        "Class C: 192.0.0.0 to 223.255.255.255 (Subnet mask 255.255.255.0)\n"
        "Class D: 224.0.0.0 to 239.255.255.255 (Multicast)\n"
        "Class E: 240.0.0.0 to 255.255.255.255 (Experimental).\n"
        "Subnetting splits a network into smaller networks using a subnet mask.\n"
        "TCP vs UDP: TCP is connection-oriented, reliable, and byte-stream based with flow control (sliding window) and congestion control (Slow Start, Congestion Avoidance). UDP is connectionless and unreliable."
    ),
    (
        "gate_13_cs_digital.txt",
        "Digital Logic: Combinational & Sequential Circuits (GATE CS/EC/EE):\n"
        "Boolean Algebra Simplification: Handled using Boolean laws or Karnaugh Maps (K-Maps). K-Maps group adjacent 1s in powers of 2 (2, 4, 8) to find Minimal Sum of Products (SOP).\n"
        "Combinational Circuits: Output depends solely on current inputs. Examples: Half Adder, Full Adder, Multiplexer (MUX), Demultiplexer, Decoders, Encoders.\n"
        "A 2^n to 1 MUX has n selection lines.\n"
        "Sequential Circuits: Output depends on current inputs and past history (possesses memory). Controlled by a clock. Examples: Latches (asynchronous) and Flip-Flops (synchronous, edge-triggered). Types of Flip-Flops: SR, JK, D, T.\n"
        "JK Flip-Flop Toggle Condition: When J=1 and K=1, the state toggles on the next clock pulse. If clock duration is too long, race-around condition occurs, which is solved by Master-Slave configuration or edge-triggering."
    ),
    (
        "gate_14_cs_coa.txt",
        "Computer Organization: Cache Memory & Pipelining (GATE CS):\n"
        "Cache Memory Mapping Schemes: Maps main memory blocks to cache lines:\n"
        "1. Direct Mapping: Memory block j maps to cache line (j mod number of cache lines).\n"
        "2. Fully Associative: A block can map to any line in cache. Tag comparison requires hardware parallel comparators.\n"
        "3. Set-Associative: Combines direct and associative. Cache is divided into sets. Block j maps to set (j mod number of sets).\n"
        "Pipelining: Executes multiple instructions concurrently in overlapping stages.\n"
        "Speedup (S) = Performance with pipeline / Performance without pipeline = Non-pipelined time / Pipelined time = k*t_n / (k + n - 1)*t_p.\n"
        "Pipeline Hazards limit speedup:\n"
        "1. Structural Hazards (resource conflicts)\n"
        "2. Data Hazards (RAW, WAR, WAW dependencies)\n"
        "3. Control Hazards (branches, jumps)."
    ),
    (
        "gate_15_cs_software.txt",
        "Software Engineering: SDLC Models & Testing (GATE CS):\n"
        "Software Development Life Cycle (SDLC) Models: Waterfall Model (linear, highly structured), Prototype Model (iterative prototyping), Spiral Model (risk-driven iteration), Agile Model (sprints, highly flexible).\n"
        "Software Testing Strategies:\n"
        "1. White Box Testing: Examines internal code structures and logic. Examples: Statement coverage, branch coverage, path coverage.\n"
        "2. Black Box Testing: Evaluates functional requirements without looking at code. Examples: Boundary Value Analysis (BVA), Equivalence Partitioning.\n"
        "Cyclomatic Complexity (M): Measures independent paths in a code block. Formula: M = E - V + 2P, where E is the number of edges, V is the number of vertices, and P is the number of connected components."
    ),

    # Electronics subjects
    (
        "gate_16_ec_networks.txt",
        "Network Theory: Theorems & Resonance (GATE EC/EE):\n"
        "Kirchhoff's Laws: Kirchhoff's Current Law (KCL) represents conservation of charge. Kirchhoff's Voltage Law (KVL) represents conservation of energy.\n"
        "Superposition Theorem: In a linear active bilateral network containing multiple sources, the response in any branch is the sum of responses due to each source acting individually, with other sources turned off (voltage sources shorted, current sources opened).\n"
        "Thevenin's Theorem: Any linear active two-terminal network can be replaced by an equivalent voltage source V_th in series with an equivalent resistance R_th.\n"
        "Norton's Theorem: Replaces the network with an equivalent current source I_sc in parallel with R_th.\n"
        "Maximum Power Transfer Theorem: Maximum power is transferred to a load when load resistance equals Thevenin's resistance (R_L = R_th). For AC networks: Z_L = Z_th^* (complex conjugate)."
    ),
    (
        "gate_17_ec_signals.txt",
        "Signals & Systems: Fourier Transform & LTI Systems (GATE EC/EE):\n"
        "A system is Linear if it satisfies Additivity and Homogeneity. It is Time-Invariant if a shift in input causes an identical shift in output.\n"
        "Linear Time-Invariant (LTI) systems are completely characterized by their impulse response h(t). The system output y(t) for any input x(t) is computed via Convolution:\n"
        "y(t) = x(t) * h(t) = Integral_{-infinity}^{infinity} x(tau) * h(t - tau) d_tau.\n"
        "Fourier Transform (FT): Converts a continuous-time signal to the frequency domain.\n"
        "Laplace Transform: Generalization of FT using s = sigma + j*omega. Used for continuous system analysis. The region of convergence (ROC) determines stability.\n"
        "Z-Transform: Discrete-time counterpart of Laplace using z = r * e^(j*omega). Stable systems have an ROC containing the unit circle."
    ),
    (
        "gate_18_ec_devices.txt",
        "Electronic Devices: Semiconductor Physics & Junctions (GATE EC):\n"
        "Intrinsic Semiconductors: Pure semiconductors (like pure Silicon). Carrier concentration n_i depends on temperature. n = p = n_i.\n"
        "Extrinsic Semiconductors: Doped with impurities. N-type has pentavalent dopants (donor concentration N_D); P-type has trivalent dopants (acceptor concentration N_A).\n"
        "Mass Action Law: Under thermal equilibrium, the product of electron and hole concentrations is constant: n * p = n_i^2.\n"
        "P-N Junction Depletion Region: Formed by diffusion of majority carriers across the junction, leaving immobile ion cores. Width of depletion region W is proportional to sqrt(1/N_A + 1/N_D). Built-in potential V_bi = V_T * ln(N_A * N_D / n_i^2).\n"
        "Forward Bias: Depletion width W decreases, allowing current to flow exponentially. Reverse Bias: W increases, blocking current except for a minor reverse saturation current."
    ),
    (
        "gate_19_ec_analog.txt",
        "Analog Circuits: BJT & Operational Amplifiers (GATE EC/EE):\n"
        "Bipolar Junction Transistor (BJT) Operating Modes:\n"
        "1. Active Mode: Emitter-Base junction forward biased, Collector-Base junction reverse biased. Used for Amplification. I_C = beta * I_B.\n"
        "2. Saturation Mode: Both junctions forward biased. Acts as a closed switch.\n"
        "3. Cut-off Mode: Both junctions reverse biased. Acts as an open switch.\n"
        "Operational Amplifiers (Op-Amps): High-gain direct-coupled differential amplifier.\n"
        "Ideal Op-Amp Characteristics: Infinite input impedance (R_in = infinity), zero output impedance (R_out = 0), infinite open-loop voltage gain (A_v = infinity), infinite bandwidth, infinite CMRR.\n"
        "Virtual Ground Concept: In negative feedback configuration, the potential difference between non-inverting (+) and inverting (-) terminals is zero (V_+ = V_-), provided open-loop gain is infinite."
    ),
    (
        "gate_20_ec_control.txt",
        "Control Systems: Stability & Frequency Response (GATE EC/EE):\n"
        "Transfer Function: Laplace transform of output divided by Laplace transform of input, assuming zero initial conditions. Poles are the roots of the denominator polynomial (characteristic equation); Zeros are roots of the numerator.\n"
        "Routh-Hurwitz Stability Criterion: A system is stable if and only if all coefficients in the first column of the Routh array are positive (no sign changes). The number of sign changes equals the number of poles in the right-half of the s-plane (unstable poles).\n"
        "Bode Plot: Logarithmic frequency response plots of magnitude and phase. Gain Margin (GM) and Phase Margin (PM) determine stability margins. Stable system: GM > 0 dB, PM > 0 degrees.\n"
        "Nyquist Stability Criterion: Relates the number of unstable closed-loop poles (Z) to open-loop poles (P) and encirclements (N) of the (-1, j0) point: Z = N + P."
    ),
    (
        "gate_21_ec_comm.txt",
        "Communications: Amplitude & Digital Modulation (GATE EC):\n"
        "Amplitude Modulation (AM): Magnitude of carrier wave varies linearly with the modulating message signal. Modulation index m = A_m / A_c. Total transmitted power P_t = P_c * (1 + m^2 / 2).\n"
        "Frequency Modulation (FM): Frequency of carrier wave varies based on message signal. Bandwidth is computed via Carson's Rule: BW = 2 * (beta + 1) * f_m, where beta is the modulation index.\n"
        "Sampling Theorem (Nyquist Rate): A band-limited signal of bandwidth W can be uniquely reconstructed from its samples if the sampling frequency f_s is at least twice the maximum frequency component: f_s >= 2W.\n"
        "Digital Modulation: Amplitude Shift Keying (ASK), Frequency Shift Keying (FSK), Phase Shift Keying (PSK), Quadrature Phase Shift Keying (QPSK). Bit Error Rate (BER) is lowest in PSK compared to ASK and FSK."
    ),
    (
        "gate_22_ec_em.txt",
        "Electromagnetics: Maxwell's Equations & Waves (GATE EC):\n"
        "Maxwell's Equations in differential form:\n"
        "1. Gauss's Law: div(D) = rho (charge density)\n"
        "2. Gauss's Law for Magnetism: div(B) = 0\n"
        "3. Faraday's Law: curl(E) = -dB/dt\n"
        "4. Ampere's Law: curl(H) = J + dD/dt (displacement current density).\n"
        "Poynting Vector (S): Represents power density and direction of propagation of electromagnetic waves: S = E x H (Watts/m^2).\n"
        "Waveguides: Rectangular metal structures used to guide high-frequency waves. Transverse Electric (TE) and Transverse Magnetic (TM) modes.\n"
        "Cutoff Frequency for TE_mn or TM_mn mode: f_c = (c / 2) * sqrt((m/a)^2 + (n/b)^2), where a and b are rectangular dimensions."
    ),
    (
        "gate_23_ec_analog_filters.txt",
        "Analog Circuits: Active Filters & Oscillators (GATE EC):\n"
        "Active Filters: Utilize active elements like Op-Amps along with resistors and capacitors (no inductors required, avoiding bulky coils at low frequencies). Types: Low-Pass, High-Pass, Band-Pass, Band-Stop, All-Pass.\n"
        "Butterworth Filter: Flat magnitude response in the passband. Chebychev Filter: Contains ripples in the passband but has a steeper cutoff roll-off.\n"
        "Oscillators: Positive feedback amplifiers satisfying Barkhausen Criterion for sustained oscillations:\n"
        "1. The loop gain magnitude is unity: |A * beta| = 1.\n"
        "2. The total phase shift around the loop is 0 or 360 degrees.\n"
        "Examples: RC Phase Shift, Wien Bridge (low frequency, 1Hz to 1MHz), Hartley, Colpitts (high frequency, RF range), Crystal (highly stable frequency)."
    ),

    # Mechanical subjects
    (
        "gate_24_me_mechanics.txt",
        "Engineering Mechanics: Statics & Dynamics (GATE ME/CE):\n"
        "Equilibrium Conditions for 2D Coplanar Force System: Sum of horizontal forces is zero (sigma F_x = 0), sum of vertical forces is zero (sigma F_y = 0), sum of moments about any point is zero (sigma M = 0).\n"
        "Friction: Limiting friction force F_s = mu_s * N, where N is the normal reaction. Dynamic friction F_k < F_s.\n"
        "Trusses: Structurally stable frames composed of members connected at joints. Solved using Method of Joints (isolated joints) or Method of Sections (cuts sections through members).\n"
        "Work-Energy Theorem: Net work done by all forces acting on a body equals the change in its kinetic energy: W_net = Delta KE = 0.5 * m * (v^2 - u^2).\n"
        "Impulse-Momentum Principle: Integral of force over time equals the change in linear momentum: Integral F dt = m * v - m * u."
    ),
    (
        "gate_25_me_materials.txt",
        "Mechanics of Materials: Stress, Strain & Hooke's Law (GATE ME/CE):\n"
        "Stress (sigma) = Force / Area. Strain (epsilon) = Change in length / Original length.\n"
        "Hooke's Law: Stress is proportional to strain within the elastic limit: sigma = E * epsilon, where E is Young's Modulus.\n"
        "Shear Stress (tau) = G * gamma, where G is Shear Modulus and gamma is shear strain.\n"
        "Relationship between elastic constants E, G, K (Bulk Modulus), and Poisson's ratio (nu):\n"
        "1. E = 2G(1 + nu)\n"
        "2. E = 3K(1 - 2nu)\n"
        "3. E = 9KG / (3K + G).\n"
        "Bending Stress Formula (Flexure Equation): M / I = sigma / y = E / R, where M is bending moment, I is Area Moment of Inertia, y is distance from neutral axis, and R is radius of curvature.\n"
        "Torsion Equation for Shafts: T / J = tau / r = G * theta / L, where J is Polar Moment of Inertia, and L is shaft length."
    ),
    (
        "gate_26_me_machines.txt",
        "Theory of Machines: Kinematic Pairs & Gears (GATE ME):\n"
        "Kinematic Pair: Connection between two links allowing relative motion. Types: Lower Pair (surface contact, e.g. sliding, turning), Higher Pair (point or line contact, e.g. gears, cams).\n"
        "Gruebler's Criterion for Plane Mechanisms: Degrees of Freedom (F) = 3(N - 1) - 2J - H, where N is the number of links, J is binary joints, and H is higher pairs.\n"
        "Gears: Toothed wheels transferring rotary motion. Law of Gearing: Angular velocity ratio remains constant during meshing. Modulus (m) = D / T (pitch diameter / number of teeth).\n"
        "Epicyclic Gear Train: A gear train where one or more gear axes rotate about another axis. Solved using tabular method. Used in differentials and automatic transmissions."
    ),
    (
        "gate_27_me_vibrations.txt",
        "Vibrations: Single Degree of Freedom Systems (GATE ME):\n"
        "Free Undamped Vibration: Natural frequency omega_n = sqrt(k / m) rad/s, where k is spring stiffness and m is mass.\n"
        "Free Damped Vibration: Modeled as m*x'' + c*x' + k*x = 0, where c is the damping coefficient.\n"
        "Damping Ratio (zeta) = c / c_c = c / (2 * sqrt(k * m)).\n"
        "1. Over-damped (zeta > 1): No oscillations, slow exponential decay.\n"
        "2. Critically damped (zeta = 1): Rapid return to equilibrium without oscillation.\n"
        "3. Under-damped (zeta < 1): Decaying oscillatory motion. Damped natural frequency omega_d = omega_n * sqrt(1 - zeta^2).\n"
        "Logarithmic Decrement (delta) = ln(x_n / x_{n+1}) = 2 * pi * zeta / sqrt(1 - zeta^2)."
    ),
    (
        "gate_28_me_fluid.txt",
        "Fluid Mechanics: Continuity & Bernoulli's Equations (GATE ME/CE):\n"
        "Fluid Properties: Density, Viscosity (Newton's Law of Viscosity: tau = mu * du/dy), Surface Tension, Capillarity.\n"
        "Continuity Equation: Represents conservation of mass: div(rho * V) + drho/dt = 0. For incompressible steady flow: A1 * V1 = A2 * V2.\n"
        "Bernoulli's Equation: Represents conservation of energy for steady, incompressible, frictionless, irrotational flow: P / (rho * g) + V^2 / (2 * g) + z = Constant, where P/(rho*g) is pressure head, V^2/2g is kinetic head, and z is potential head.\n"
        "Flow Measurement Devices: Venturimeter (measures discharge, high coefficient of discharge C_d ~ 0.98), Orificemeter (low C_d ~ 0.6), Pitot tube (measures local velocity)."
    ),
    (
        "gate_29_me_thermo.txt",
        "Thermodynamics: Laws & Power Cycles (GATE ME):\n"
        "Zeroth Law: Defines Temperature and thermal equilibrium.\n"
        "First Law: Conservation of energy. For a closed system undergoing a process: Q - W = Delta U. For a steady-flow open system: SFEE (Steady Flow Energy Equation).\n"
        "Second Law: Introduces Entropy. Kelvin-Planck Statement: It is impossible to construct a heat engine operating in a cycle to convert all heat from a single reservoir into work (efficiency < 100%). Clausius Statement: Heat cannot flow spontaneously from cold to hot.\n"
        "Carnot Cycle: Highly ideal cycle with highest efficiency: eta = 1 - T_L / T_H.\n"
        "Power Cycles: Otto Cycle (constant volume heat addition, spark ignition engines), Diesel Cycle (constant pressure heat addition, compression ignition engines), Rankine Cycle (vapor power cycle using steam)."
    ),
    (
        "gate_30_me_heat.txt",
        "Heat Transfer: Conduction, Convection & Radiation (GATE ME/CH):\n"
        "Conduction: Governed by Fourier's Law: q = -k * A * dT/dx, where k is thermal conductivity, and dT/dx is temperature gradient.\n"
        "Convection: Heat transfer between solid surface and fluid. Governed by Newton's Law of Cooling: q = h * A * (T_s - T_infinity), where h is convective heat transfer coefficient. Dimensionless parameters: Nusselt number (Nu = hL/k), Reynolds (Re), Prandtl (Pr).\n"
        "Radiation: Electromagnetic wave heat transfer. Stefan-Boltzmann Law for blackbodies: E = sigma * A * T^4, where T is absolute temperature and sigma = 5.67 * 10^-8 W/m^2*K^4.\n"
        "Heat Exchangers: Devices transferring heat between fluids. Analyzed using LMTD (Log Mean Temperature Difference) or NTU-Effectiveness method."
    ),
    (
        "gate_31_me_manufacturing.txt",
        "Manufacturing Engineering: Metal Cutting & Machining (GATE ME):\n"
        "Orthogonal vs Oblique Metal Cutting: Orthogonal: Cutting edge is perpendicular to feed direction. Oblique: Cutting edge is inclined at an angle.\n"
        "Merchant's Analysis: Relates shear angle (phi), friction angle (beta), and rake angle (alpha): 2*phi + beta - alpha = pi/2.\n"
        "Taylor's Tool Life Equation: V * T^n = C, where V is cutting speed, T is tool life, n is exponent depending on tool material (HSS ~ 0.1, Carbide ~ 0.25, Ceramic ~ 0.4), and C is constant.\n"
        "Casting Processes: Pattern allowance (shrinkage, draft), Gating system design (choke area calculation), Solidification time modeled by Chvorinov's Rule: t_s = B * (V / A)^2, where V is casting volume and A is surface area."
    ),

    # Electrical Engineering subjects
    (
        "gate_32_ee_machines.txt",
        "Electrical Machines: Transformers & Induction Motors (GATE EE):\n"
        "Single-Phase Transformer: Static device transferring AC electrical energy between circuits. Employs mutual induction. EMF equation: E = 4.44 * f * N * phi_m. Losses: Iron/Core losses (hysteresis, eddy current - constant) and Copper/I^2R losses (variable with load).\n"
        "DC Machines: Contain armature winding on rotor and field winding on stator. DC Generator back EMF: E_g = (phi * Z * N / 60) * (P / A), where P is poles, A is parallel paths.\n"
        "Three-Phase Induction Motor: Self-starting motor operating on rotating magnetic fields (RMF) generated by stator. Rotor runs at speed N_r < synchronous speed N_s.\n"
        "Slip (s) = (N_s - N_r) / N_s. Rotor frequency f_r = s * f."
    ),
    (
        "gate_33_ee_power.txt",
        "Power Systems: Transmission Lines & Faults (GATE EE):\n"
        "Transmission Line Constants: R, L, C, G parameters. Short transmission lines (L < 80km): Capacitance is neglected. Medium lines (80-250km): Modeled using Nominal-T or Nominal-Pi methods. Long lines (>250km): Distributed parameters.\n"
        "Ferranti Effect: In long, unloaded or lightly loaded lines, receiving end voltage exceeds sending end voltage due to charging current: V_r > V_s.\n"
        "Load Flow Analysis: Computes voltage magnitudes and angles at buses. Solved iteratively using Gauss-Seidel method (slow, low memory) or Newton-Raphson method (fast quadratic convergence, high memory).\n"
        "Symmetrical Components: Unbalanced vectors are decomposed into Positive Sequence, Negative Sequence, and Zero Sequence vectors to analyze unsymmetrical faults (LG, LL, LLG)."
    ),
    (
        "gate_34_ee_powerelectronics.txt",
        "Power Electronics: Converters & SCR (GATE EE):\n"
        "Silicon Controlled Rectifier (SCR): A 4-layer, 3-junction PNPN thyristor device. Controlled by gate trigger pulse. Commutation: Turns off SCR by dropping current below holding current.\n"
        "Phase Controlled Rectifiers: Converts AC to variable DC using thyristors. Average output voltage for 1-phase fully controlled converter with highly inductive load: V_dc = (2 * V_m / pi) * cos(alpha), where alpha is firing angle.\n"
        "DC-to-DC Converters (Choppers): Step-up (Boost) or Step-down (Buck) DC voltages.\n"
        "Buck Converter Duty Cycle: D = V_out / V_in. Boost Converter: V_out = V_in / (1 - D).\n"
        "Inverters: Converts DC to variable AC. Pulse Width Modulation (PWM) controls output voltage harmonic content."
    ),
    (
        "gate_35_ee_measurements.txt",
        "Electrical Measurements: Bridge Circuits & Instruments (GATE EE):\n"
        "Measurement Bridges: Balanced circuits used to measure passive values:\n"
        "1. Wheatstone Bridge: Measures medium resistance.\n"
        "2. Kelvin Double Bridge: Measures low resistance (eliminates lead contact resistance).\n"
        "3. Maxwell's Bridge / Hay's Bridge: Measures medium / high Q factor inductance.\n"
        "4. Schering Bridge: Measures capacitance and dissipation factor.\n"
        "5. Wien Bridge: Measures AC frequency.\n"
        "Measuring Instruments: Permanent Magnet Moving Coil (PMMC) (deflection proportional to average DC, uniform scale, highly accurate), Moving Iron (MI) (deflection proportional to RMS current squared, non-uniform scale, measures AC and DC), Dynamometer (measures AC/DC power)."
    ),
    (
        "gate_36_ee_fields.txt",
        "Electromagnetic Fields: Electrostatics & Magnetostatics (GATE EE):\n"
        "Coulomb's Law: Force between point charges F = q1*q2 / (4 * pi * epsilon * r^2).\n"
        "Electric Field Intensity (E): Force per unit charge. Potential V = Integral -E dl.\n"
        "Biot-Savart's Law: Magnetic field intensity dH due to differential current element I dl: dH = (I dl x a_r) / (4 * pi * r^2).\n"
        "Ampere's Circuital Law: Line integral of H around closed path equals enclosed current: Integral H dl = I_enclosed.\n"
        "Boundary Conditions:\n"
        "1. Electrostatic boundary: Tangential component of E is continuous (E_t1 = E_t2); normal component of D is discontinuous by surface charge: D_n1 - D_n2 = rho_s.\n"
        "2. Magnetostatic boundary: Tangential component of H is discontinuous by surface current H_t1 - H_t2 = K; normal component of B is continuous (B_n1 = B_n2)."
    ),

    # Engineering Mathematics subjects
    (
        "gate_37_math_linear.txt",
        "Engineering Mathematics: Linear Algebra (GATE ALL):\n"
        "System of Linear Equations: Expressed as Ax = B. Ranked as:\n"
        "1. Consistent (has solutions): rank(A) = rank([A|B]). Unique solution if rank = n (number of variables). Infinite solutions if rank < n.\n"
        "2. Inconsistent (no solution): rank(A) < rank([A|B]).\n"
        "Eigenvalues and Eigenvectors: Characteristic equation: det(A - lambda * I) = 0.\n"
        "Cayley-Hamilton Theorem: Every square matrix satisfies its own characteristic equation. Used to find A^-1 and higher powers of A.\n"
        "Properties of Eigenvalues:\n"
        "1. Sum of eigenvalues equals the Trace of matrix (sum of diagonal elements).\n"
        "2. Product of eigenvalues equals the Determinant of matrix.\n"
        "3. Real symmetric matrices have real eigenvalues and orthogonal eigenvectors."
    ),
    (
        "gate_38_math_calculus.txt",
        "Engineering Mathematics: Calculus & Limits (GATE ALL):\n"
        "Limits: Solved using standard limit theorems. If indeterminate forms occur (0/0 or infinity/infinity), apply L'Hopital's Rule (differentiate numerator and denominator separately).\n"
        "Mean Value Theorems:\n"
        "1. Rolle's Theorem: If f(x) is continuous in [a, b] and differentiable in (a, b) and f(a) = f(b), there exists c in (a, b) such that f'(c) = 0.\n"
        "2. Lagrange's Mean Value Theorem: Continuous and differentiable, there exists c in (a, b) such that f'(c) = (f(b) - f(a)) / (b - a).\n"
        "Maxima and Minima: For 1D function f(x), stationary points where f'(x) = 0. If f''(x) < 0, it is a local maximum; if f''(x) > 0, local minimum. If f''(x) = 0, check higher derivatives."
    ),
    (
        "gate_39_math_differential.txt",
        "Engineering Mathematics: Differential Equations (GATE ALL):\n"
        "First Order Linear Differential Equations: Form dy/dx + P(x)y = Q(x).\n"
        "Solved using Integrating Factor (IF) = e^(Integral P(x) dx). General solution: y * IF = Integral (Q(x) * IF) dx + C.\n"
        "Second Order Homogeneous Linear ODE: a * y'' + b * y' + c * y = 0.\n"
        "Characteristic auxiliary equation: a*m^2 + b*m + c = 0.\n"
        "1. Real distinct roots m1, m2: y = C1 * e^(m1*x) + C2 * e^(m2*x).\n"
        "2. Real equal roots m1 = m2: y = (C1 + C2*x) * e^(m1*x).\n"
        "3. Complex roots alpha +/- j*beta: y = e^(alpha*x) * (C1 * cos(beta*x) + C2 * sin(beta*x)).\n"
        "Non-homogeneous equations require finding the Particular Integral (PI) along with the Complementary Function (CF): y = CF + PI."
    ),
    (
        "gate_40_math_probability.txt",
        "Engineering Mathematics: Probability & Distributions (GATE ALL):\n"
        "Conditional Probability: P(A|B) = P(A intersection B) / P(B).\n"
        "Bayes Theorem: P(A_i | B) = P(B | A_i) * P(A_i) / (Sigma P(B | A_j) * P(A_j)). Used to compute reverse conditional probabilities.\n"
        "Probability Distributions:\n"
        "1. Binomial Distribution (discrete): P(X = x) = nCx * p^x * (1-p)^{n-x}. Mean = n*p, Variance = n*p*(1-p).\n"
        "2. Poisson Distribution (discrete, rare events): P(X = x) = (lambda^x * e^-lambda) / x!. Mean = lambda, Variance = lambda.\n"
        "3. Exponential Distribution (continuous): f(x) = lambda * e^(-lambda*x). Mean = 1/lambda.\n"
        "4. Normal Distribution (continuous, symmetric bell curve): Characterized by mean mu and standard deviation sigma. Standard normal variable Z = (X - mu) / sigma."
    ),
    (
        "gate_41_math_numerical.txt",
        "Engineering Mathematics: Numerical Methods (GATE ALL):\n"
        "Root Finding Methods:\n"
        "1. Bisection Method: Interval halving. Always converges, but slowly.\n"
        "2. Newton-Raphson Method: Uses tangents. Formula: x_{n+1} = x_n - f(x_n) / f'(x_n). Quadratic convergence (rate of convergence is 2), but diverges if f'(x) is close to zero.\n"
        "Numerical Integration (Quadrature):\n"
        "1. Trapezoidal Rule: Approximates area using trapezoids. Error order is O(h^2). Exact for linear polynomials.\n"
        "2. Simpson's 1/3 Rule: Approximates using parabolas. Requires even number of intervals. Error order O(h^4). Exact for quadratic and cubic polynomials.\n"
        "3. Simpson's 3/8 Rule: Requires intervals as multiples of 3. Error order O(h^4)."
    ),

    # General Aptitude subjects
    (
        "gate_42_aptitude_quantitative.txt",
        "General Aptitude: Quantitative Aptitude (GATE ALL):\n"
        "Key topics and equations in Quantitative Aptitude:\n"
        "1. Percentages & Profit/Loss: Profit % = (SP - CP)/CP * 100. Discount % = (MP - SP)/MP * 100.\n"
        "2. Ratio & Proportion: Direct variation x = k*y; inverse variation x = k/y.\n"
        "3. Time, Speed and Distance: Speed = Distance / Time. Average Speed for equal distance intervals = 2*v1*v2 / (v1 + v2). Relative speed: sum of speeds if moving in opposite directions, difference if moving in same direction.\n"
        "4. Work and Time: If A does work in D1 days and B in D2 days, working together they complete it in D1*D2 / (D1 + D2) days. Work done = Rate * Time.\n"
        "5. Permutations & Combinations: nPr = n! / (n-r)! (arrangement). nCr = n! / (r! * (n-r)!) (selection)."
    ),
    (
        "gate_43_aptitude_logical.txt",
        "General Aptitude: Analytical Aptitude & Logic (GATE ALL):\n"
        "Analytical Aptitude involves logical reasoning, deduction, and pattern recognition.\n"
        "Syllogisms: Statements and logical conclusions. Solved using Venn Diagrams. Rules:\n"
        "- 'All A are B': A is a subset of B.\n"
        "- 'Some A are B': Intersecting circles A and B.\n"
        "- 'No A is B': Disjoint circles A and B.\n"
        "Coding-Decoding: Mapping words to numbers or letters based on alphabet shifts.\n"
        "Blood Relations: Family trees mapped vertically by generations (grandparents, parents, children) and horizontally for siblings and spouses."
    ),
    (
        "gate_44_aptitude_spatial.txt",
        "General Aptitude: Spatial Aptitude (GATE ALL):\n"
        "Spatial Aptitude assesses cognitive ability to manipulate 2D and 3D shapes.\n"
        "1. Transformation of Shapes: Translation, rotation, mirroring, scaling of shapes.\n"
        "2. Paper Folding and Cutting: Predicting the final shape when a folded paper is cut and unfolded. Mapped using mirror reflections across fold lines.\n"
        "3. Block Assemblies & Groups: Counting hidden cubes in a 3D block stack.\n"
        "4. Cubes and Dice: Identifying opposite faces of a folded 3D cube. Rule: In a standard 2D net layout of a cube, alternate faces are opposite to each other."
    ),
    (
        "gate_45_aptitude_verbal.txt",
        "General Aptitude: Verbal Aptitude (GATE ALL):\n"
        "Verbal Aptitude measures language proficiency, reading comprehension, and basic grammar.\n"
        "1. Tenses and Agreement: Subject-verb agreement (singular subject takes singular verb). Correct usage of tenses (past, present, future perfect).\n"
        "2. Prepositions and Conjunctions: Appropriate contextual choice of prepositions (e.g. 'independent of' rather than 'independent from').\n"
        "3. Vocabulary: Synonyms, antonyms, and analogies. Analogy maps parallel relationships: 'A is to B as C is to D'.\n"
        "4. Reading Comprehension: Drawing logical inferences and identifying the central theme from a given short passage. Answers must rely strictly on information stated in the passage, avoiding external assumptions."
    ),
    (
        "gate_46_aptitude_data.txt",
        "General Aptitude: Data Interpretation (GATE ALL):\n"
        "Data Interpretation involves extracting and analyzing information presented in tabular and graphical formats.\n"
        "1. Tables: Raw row-column numbers. Requires fast mental arithmetic for averages, ratios, and percentages.\n"
        "2. Bar Charts: Discrete categories comparison. Height represents frequency/value.\n"
        "3. Pie Charts: Proportional distribution of parts to a whole. Total angle is 360 degrees. Sector angle = (Value / Total Value) * 360.\n"
        "4. Line Graphs: Shows trends of variables over time. Slopes indicate rate of change."
    ),

    # Preparation & Strategy
    (
        "gate_47_prep_6months.txt",
        "GATE 6-Month Preparation Strategy & Timeline:\n"
        "Month 1-3: Concepts Mastery & Core Subjects. Study 2 technical subjects concurrently. Read reference books or watch lectures, solve immediate chapter-wise questions.\n"
        "Month 4: Finish remaining technical syllabus. Start short note preparation (formula sheets, key theorems). Begin solving topic-wise test series.\n"
        "Month 5: Subject-wise revision. Solve past 10 years' GATE Previous Year Questions (PYQs) multiple times. PYQs are crucial as they repeat question models.\n"
        "Month 6: Full-length Mock Tests & Revision. Take 2-3 mock tests per week under actual 3-hour exam conditions. Analyze weak areas, revise short notes. Do not learn new topics in the final month."
    ),
    (
        "gate_48_prep_mocktest.txt",
        "Mock Test Analysis & Revision Guide for GATE:\n"
        "Taking mock tests without thorough analysis is ineffective. Follow the Three-Pass Mock Analysis strategy:\n"
        "1. Categorize mistakes: Conceptual errors (lack of understanding), Calculation errors (silly mistakes), and Time management errors (ran out of time).\n"
        "2. Conceptual Errors: Revise the entire topic immediately from reference notes and solve 10 practice questions.\n"
        "3. Calculation Errors: Practice step-by-step arithmetic without using external calculators (use the official virtual scientific calculator provided on-screen during the exam).\n"
        "Maintain a 'Mistake Book' where you write down every question you got wrong and its correct solution. Review this book weekly during revision."
    ),
    (
        "gate_49_prep_mistakes.txt",
        "Common Mistakes to Avoid in GATE Exam:\n"
        "Many highly prepared students score poorly due to tactical errors. Avoid these common traps:\n"
        "1. Neglecting General Aptitude and Math: Together, they contribute 28% of total marks and are generally easier to score than core technical subjects. Ensure daily practice for aptitude.\n"
        "2. Not practicing with the Virtual Scientific Calculator: The GATE exam does not allow physical calculators. The on-screen virtual calculator is slower and requires practice for complex calculations.\n"
        "3. Over-attempting with Guesswork: GATE has negative marking (1/3rd mark deducted for wrong MCQ answers; 2/3rd for 2-mark MCQs). Numerical Answer Type (NAT) and Multiple Select Questions (MSQ) do not have negative marking, so these should be fully attempted.\n"
        "4. Poor Time Management: Spending more than 5 minutes on a single question. If stuck, mark for review and move on."
    ),
    (
        "gate_50_prep_virtual_calculator.txt",
        "Mastering the GATE Virtual Scientific Calculator:\n"
        "The GATE exam provides a customized browser-based virtual scientific calculator.\n"
        "Key operational guidelines:\n"
        "1. No keyboard input: All values must be clicked using the mouse, which is slower. Get used to clicking precisely.\n"
        "2. Order of operations: It uses scientific notation. For trigonometric functions, enter the angle first then click 'sin' or 'cos'. For example, to calculate sin(30), click '30' then 'sin', not 'sin' then '30'.\n"
        "3. Memory functions: Use MC (Memory Clear), MR (Memory Recall), MS (Memory Store), and M+ (Memory Add) to store intermediate values and avoid writing them down on paper, saving time.\n"
        "4. Degree vs Radian: Ensure the correct mode is selected (Degree is default, but calculus/integration limits require Radian mode)."
    )
]

def main():
    logger.info("=== Starting Generation of 50 GATE Exam Documents ===")
    
    # Create directory if it doesn't exist
    if not os.path.exists(GATE_DOCS_DIR):
        os.makedirs(GATE_DOCS_DIR)
        logger.info(f"Created directory: {GATE_DOCS_DIR}")
        
    generated_files = []
    
    # Write each file
    for filename, content in gate_docs_data:
        file_path = os.path.join(GATE_DOCS_DIR, filename)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            generated_files.append(file_path)
            logger.info(f"Generated: {filename}")
        except Exception as e:
            logger.error(f"Failed to write {filename}: {e}")
            
    logger.info(f"Successfully generated {len(generated_files)} files in {GATE_DOCS_DIR}")
    
    # Process & Index into ChromaDB
    logger.info("Indexing generated documents into persistent ChromaDB...")
    all_chunks = []
    
    for file_path in generated_files:
        filename = os.path.basename(file_path)
        try:
            with open(file_path, "rb") as f:
                file_bytes = f.read()
                
            # Process & chunk
            chunks = process_uploaded_file(
                file_name=filename,
                file_bytes=file_bytes,
                chunk_size=1000,
                chunk_overlap=200
            )
            all_chunks.extend(chunks)
        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            
    if all_chunks:
        logger.info(f"Committing {len(all_chunks)} chunks to ChromaDB...")
        success = add_documents(all_chunks)
        if success:
            logger.info(f"Index updated! Current DB count: {get_document_count()} chunks.")
            logger.info("Files currently indexed in database:")
            for file_info in get_indexed_files():
                logger.info(f"- {file_info['name']} ({file_info['chunk_count']} chunks)")
            logger.info("✅ 50 GATE Exam documents have been successfully generated and fully indexed!")
        else:
            logger.error("Failed to commit chunks to ChromaDB.")
    else:
        logger.warning("No chunks were processed for indexing.")
        
    clean_temp_dir()

if __name__ == "__main__":
    main()
