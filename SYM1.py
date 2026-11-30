import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

import mpmath as mp
import sympy as sp


mp.mp.dps = 48
TOLERANCE = mp.mpf("1e-35")
REPORT = []


def record(*items):
    REPORT.append(" | ".join(map(str, items)))


def digits(value, count=24):
    return mp.nstr(value, count)


def close(left, right):
    assert abs(left - right) <= TOLERANCE * max(1, abs(left), abs(right)), (left, right)


def commute(left, right):
    return left * right - right * left


def trace(matrix):
    return sum(matrix[index, index] for index in range(matrix.rows))


def to_mp(matrix):
    return mp.matrix([[mp.mpc(str(sp.re(value).evalf(mp.mp.dps + 4)),
                              str(sp.im(value).evalf(mp.mp.dps + 4)))
                       for value in row] for row in matrix.tolist()])


def rotate(word, shift):
    return word[shift:] + word[:shift]


def rotations(word):
    return {rotate(word, shift) for shift in range(len(word))}


def replace(word, sites, letters):
    updated = list(word)
    for site, letter in zip(sites, letters):
        updated[site] = letter
    return tuple(updated)


def swapped(word, site):
    neighbor = (site + 1) % len(word)
    return replace(word, (site, neighbor), (word[neighbor], word[site]))


def triple_images(word, site):
    sites = tuple((site + offset) % len(word) for offset in range(3))
    a, b, c = (word[index] for index in sites)
    return replace(word, sites, (c, a, b)), replace(word, sites, (b, c, a))


def word_text(word):
    return "".join(map(str, word))


def xxx_hamiltonian(word):
    terms = Counter({word: len(word)})
    for site in range(len(word)):
        terms[swapped(word, site)] -= 1
    return terms


def xxx_charge(word):
    terms = Counter()
    for site in range(len(word)):
        plus, minus = triple_images(word, site)
        terms[plus] += 1
        terms[minus] -= 1
    return terms


@lru_cache(maxsize=None)
def orbit_basis(length, impurities):
    lookup = {}
    orbits = []
    for positions in combinations(range(length), impurities):
        word = replace((0,) * length, positions, (1,) * impurities)
        if word not in lookup:
            orbit = tuple(sorted(rotations(word)))
            lookup.update((member, len(orbits)) for member in orbit)
            orbits.append(orbit)
    return orbits, lookup


def orbit_matrix(length, impurities, action, out_impurities=None):
    source, _ = orbit_basis(length, impurities)
    target, lookup = orbit_basis(length, impurities if out_impurities is None else out_impurities)
    result = sp.zeros(len(target), len(source))
    for column, orbit in enumerate(source):
        for word, coefficient in action(orbit[0]).items():
            if coefficient:
                row = lookup[word]
                result[row, column] += coefficient
    return result


def unit_orbit_matrix(matrix, source, target=None):
    if target is None:
        target = source
    return mp.matrix([
        [matrix[row, column] * mp.sqrt(mp.mpf(len(source[column])) / len(target[row]))
         for column in range(matrix.cols)] for row in range(matrix.rows)
    ])


def top_state(length, impurities):
    orbits, _ = orbit_basis(length, impurities)
    hamiltonian = unit_orbit_matrix(orbit_matrix(length, impurities, xxx_hamiltonian), orbits)
    energies, waves = mp.eigsy(hamiltonian)
    wave = waves[:, len(energies) - 1]
    if cover_overlap(orbits, wave, 0) < 0:
        wave = -wave
    return orbits, wave, energies[len(energies) - 1], energies[len(energies) - 2]


def signed_roots(positive):
    return list(positive) + [-value for value in positive]


def paired_roots(length, impurities):
    def equations(*positive):
        roots = signed_roots(positive)
        return [2 * length * mp.atan(2 * value)
                - 2 * sum(mp.atan(value - other) for other in roots)
                - (2 * index + 1) * mp.pi for index, value in enumerate(positive)]

    initial = [mp.tan((2 * index + 1) * mp.pi / (2 * length)) / 2
               for index in range(impurities // 2)]
    positive = list(mp.findroot(equations, initial, tol=mp.eps * 100))
    for value in equations(*positive):
        close(value, 0)
    return positive


def gaudin_ratio(length, positive):
    roots = signed_roots(positive)
    size = len(positive)
    kernel = lambda value: 2 / (1 + value ** 2)
    gaudin = mp.matrix(size, 2 * size)
    for row, value in enumerate(positive):
        for column, other in enumerate(roots):
            gaudin[row, column] = kernel(value - other)
            if row == column:
                gaudin[row, column] += (length / (value ** 2 + mp.mpf("0.25"))
                                        - sum(kernel(value - root) for root in roots))
    plus = mp.matrix([[gaudin[i, j] + gaudin[i, size + j] for j in range(size)]
                      for i in range(size)])
    minus = mp.matrix([[gaudin[i, j] - gaudin[i, size + j] for j in range(size)]
                       for i in range(size)])
    return mp.det(plus) / mp.det(minus)


def cover_overlap(orbits, wave, imbalance, shift=0):
    def weight(word):
        shifted = rotate(word, shift)
        return mp.fprod(1 if a == b else mp.j * imbalance * (1 if a == 0 else -1)
                        for a, b in zip(shifted[::2], shifted[1::2]))

    return mp.re(sum(wave[index] / mp.sqrt(len(orbit)) * sum(map(weight, orbit))
                     for index, orbit in enumerate(orbits)))


def spin_one_product(length, roots, imbalance):
    return mp.sqrt(gaudin_ratio(length, roots)) * mp.fprod(
        (root ** 2 + imbalance ** 2 / 4) / (root * mp.sqrt(root ** 2 + mp.mpf("0.25")))
        for root in roots)


def raising(links):
    widths = [links[0].cols] + [link.rows for link in links]
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    result = sp.zeros(offsets[-1])
    for index, link in enumerate(links):
        result[offsets[index + 1]:offsets[index + 2],
               offsets[index]:offsets[index + 1]] = link
    return result


def physical_letters(generator, denominator):
    conjugate = generator.conjugate().transpose()
    imaginary_unit = sp.I if isinstance(generator, sp.MatrixBase) else mp.j
    return (generator + conjugate) / denominator, (generator - conjugate) / (imaginary_unit * denominator)


def matrix_word(letters, word):
    value = letters[word[0]]
    for index in word[1:]:
        value = value * letters[index]
    return trace(value)


def orbit_trace(orbits, wave, letters):
    return sum(wave[index] * mp.sqrt(len(orbit)) * matrix_word(letters, orbit[0])
               for index, orbit in enumerate(orbits))


def two_impurity_trace(length, mode, letters):
    angle = 2 * mp.pi * mode / (length - 1)
    z_field, w_field = letters
    return sum((length - distance) * mp.cos(angle * (distance - mp.mpf("0.5")))
               * trace(z_field ** (length - distance - 1) * w_field
                       * z_field ** (distance - 1) * w_field)
               for distance in range(1, length)) / mp.sqrt(mp.mpf(length * (length - 1)) / 4)


def finite_bethe_checks():
    record("Appendix C.1", "eq:numericalroots", "eq:numericalbethetable")
    for length, impurities, imbalances in [(8, 4, ("0", ".2", ".5", ".8", "1")),
                                            (12, 6, ("0", ".5", ".8"))]:
        orbits, wave, energy, second = top_state(length, impurities)
        roots = paired_roots(length, impurities)
        bethe_energy = sum(2 / (value ** 2 + mp.mpf("0.25")) for value in roots)
        close(energy, bethe_energy)
        assert energy > second
        record((length, impurities), "orbits", len(orbits), "positive roots", *(digits(x) for x in roots))
        record("energy", digits(energy), "second energy", digits(second),
               "Bethe energy error", digits(abs(energy - bethe_energy), 5))
        record("d", "direct covering", "factorized covering", "absolute error")
        for value in imbalances:
            imbalance = mp.mpf(value)
            direct = cover_overlap(orbits, wave, imbalance)
            factorized = spin_one_product(length, roots, imbalance)
            close(direct, factorized)
            record(value, digits(direct), digits(factorized), digits(abs(direct - factorized), 5))
        if length == 8:
            eight_site_data = orbits, wave, roots

    orbits, wave, roots = eight_site_data
    first = sp.diag(3, 2)
    second = sp.diag(1, 8)
    generator = to_mp(raising([first.applyfunc(sp.sqrt), second.applyfunc(sp.sqrt)]))
    radius = mp.mpf(2)
    coupling = 2 * mp.pi ** 2
    wick = (4 * mp.pi ** 2 / coupling) ** 4 / mp.sqrt(8)
    classical = physical_letters(generator, 2 * mp.sqrt(2) * radius)
    direct = wick * orbit_trace(orbits, wave, classical)
    common = wick / (2 ** 4 * radius ** 8)
    channels = [((p + q) / mp.mpf(4), (p - q) / mp.mpf(p + q)) for p, q in [(3, 1), (2, 8)]]
    covers = [common * sum(scale ** 4 * cover_overlap(orbits, wave, d, shift)
                           for scale, d in channels) for shift in range(2)]
    factorized = 2 * common * sum(scale ** 4 * spin_one_product(8, roots, d) for scale, d in channels)
    close(direct, sum(covers))
    close(direct, factorized)
    record("eq:fulltracenumeric", "direct", "cover 0", "cover 1", "factorized")
    record(*(digits(mp.re(value)) for value in [direct, *covers, factorized]))
    record("absolute trace errors", digits(abs(direct - sum(covers)), 5),
           digits(abs(direct - factorized), 5))
    record("")
    return eight_site_data


def spin32_product(length, roots, ratio):
    offset = mp.sqrt(mp.mpf("0.25") + ratio ** -2)
    root_norm = mp.fprod(mp.sqrt(root ** 2 + mp.mpf("0.25")) / root for root in roots)
    channels = sum(
        (offset + mp.mpf(sign) / 2) ** length
        * mp.fprod((root ** 2 + (offset - sign) ** 2) / (root ** 2 + offset ** 2)
                   for root in roots)
        for sign in (-1, 1))
    return 2 * (ratio / 2) ** length * mp.sqrt(gaudin_ratio(length, roots)) * root_norm * channels


def spin32_checks(eight_site_data):
    record("Appendix C.4", "eq:spin32directfour", "eq:spin32numerics")
    record("L", "M", "rho", "direct trace", "Baxter product", "absolute error")
    for length, impurities, ratio in [(4, 2, mp.mpf(1)), (6, 2, mp.mpf(1)), (8, 2, mp.mpf(2)),
                                       (8, 4, mp.mpf(1)), (8, 4, 2 / mp.sqrt(3)), (8, 4, mp.mpf(2))]:
        generator = mp.matrix(4)
        for index, link in enumerate((1, ratio, 1)):
            generator[index + 1, index] = link
        letters = physical_letters(generator, 2)
        if impurities == 2:
            roots = [mp.cot(mp.pi / (length - 1)) / 2]
            direct = abs(two_impurity_trace(length, 1, letters))
        else:
            orbits, wave, roots = eight_site_data
            direct = abs(orbit_trace(orbits, wave, letters))
        factorized = spin32_product(length, roots, ratio)
        close(direct, factorized)
        if length == 4:
            close(direct, (1 + (1 - ratio ** 2) ** 2) / (2 * mp.sqrt(3)))
        record(length, impurities, digits(ratio), digits(direct), digits(factorized),
               digits(abs(direct - factorized), 5))
    record("")


def transfer_action(word):
    terms = Counter()
    for initial in (0, 1):
        paths = {(word, initial, 0): 1}
        for site in reversed(range(len(word))):
            next_paths = Counter()
            for (state, auxiliary, degree), coefficient in paths.items():
                next_paths[state, auxiliary, degree + 1] += coefficient
                exchanged = replace(state, (site,), (auxiliary,))
                next_paths[exchanged, state[site], degree] += coefficient
            paths = next_paths
        for (state, auxiliary, degree), coefficient in paths.items():
            if initial == auxiliary:
                terms[state, degree] += coefficient
    return terms


def transfer_coefficients(orbits, wave, length, impurities):
    _, lookup = orbit_basis(length, impurities)
    coefficients = [mp.mpc(0) for _ in range(length + 1)]
    wave_adj = wave.transpose_conj()
    for column, orbit in enumerate(orbits):
        for (word, degree), coefficient in transfer_action(orbit[0]).items():
            row = lookup[word]
            scale = mp.sqrt(mp.mpf(len(orbit)) / len(orbits[row]))
            coefficients[degree] += wave_adj[row] * wave[column] * coefficient * scale
    return coefficients


def polynomial_product(first, second):
    result = [mp.mpc(0) for _ in range(len(first) + len(second) - 1)]
    for i, left in enumerate(first):
        for j, right in enumerate(second):
            result[i + j] += left * right
    return result


def linear_power(power, constant, slope=1):
    return [int(sp.binomial(power, degree)) * constant ** (power - degree) * slope ** degree
            for degree in range(power + 1)]


def baxter_roots(length, impurities, transfer):
    transformed = [mp.j ** length * sum(transfer[order] * int(sp.binomial(order, degree))
                                        * mp.mpf("-0.5") ** (order - degree) * (-mp.j) ** degree
                                        for order in range(degree, length + 1))
                   for degree in range(length + 1)]
    columns = []
    for power in range(impurities + 1):
        left = [mp.mpc(0)] * power + transformed
        forward = polynomial_product(linear_power(length, mp.j / 2), linear_power(power, -mp.j))
        backward = polynomial_product(linear_power(length, -mp.j / 2), linear_power(power, mp.j))
        column = [a - b - c for a, b, c in zip(left, forward, backward)]
        columns.append(column + [mp.mpc(0)] * (impurities - power))
    degrees = list(range(length - 2, length + impurities - 2))
    matrix = mp.matrix([[columns[column][degree] for column in range(impurities)] for degree in degrees])
    rhs = mp.matrix([-columns[-1][degree] for degree in degrees])
    coefficients = list(mp.lu_solve(matrix, rhs)) + [mp.mpf(1)]
    for degree in range(length + impurities + 1):
        close(sum(coefficients[column] * columns[column][degree] for column in range(impurities + 1)), 0)
    for value in coefficients:
        close(mp.im(value), 0)
    roots = mp.polyroots([mp.re(value) for value in reversed(coefficients)], maxsteps=200, extraprec=60)
    return coefficients, sorted(roots, key=lambda value: (mp.re(value), mp.im(value)))


def deformation(epsilon):
    return sp.diag(1, 2), sp.Matrix([[1, epsilon], [0, sp.sqrt(2 - epsilon ** 2)]])


def unpaired_state():
    length, impurities = 10, 4
    orbits, _ = orbit_basis(length, impurities)
    charge = orbit_matrix(length, impurities, xxx_charge)
    hamiltonian = orbit_matrix(length, impurities, xxx_hamiltonian)
    s_plus = orbit_matrix(length, impurities, lambda word: Counter(
        replace(word, (site,), (0,)) for site, digit in enumerate(word) if digit), impurities - 1)
    squared = -(charge ** 2)
    identity = sp.eye(len(orbits))
    selector = squared * (squared ** 3 - 45 * squared ** 2 + 621 * squared - 2592 * identity)
    z = sp.Symbol("z")
    characteristic = (sp.I * charge).charpoly(z).as_expr()
    quartic = z ** 4 - 93 * z ** 2 + 1501
    sextic = z ** 6 - 45 * z ** 4 + 621 * z ** 2 - 2592
    assert sp.expand(characteristic - z ** 12 * quartic * sextic) == 0
    assert (squared - 23 * hamiltonian + 80 * identity) * selector == sp.zeros(len(orbits))
    assert s_plus * selector == sp.zeros(s_plus.rows, s_plus.cols)
    charges, waves = mp.eighe(mp.j * unit_orbit_matrix(charge, orbits))
    wave = waves[:, len(orbits) - 1]
    charge_value = charges[len(orbits) - 1]
    close(charge_value, mp.sqrt((93 + 23 * mp.sqrt(5)) / 2))
    energy = (wave.transpose_conj() * unit_orbit_matrix(hamiltonian, orbits) * wave)[0]
    close(energy, (11 + mp.sqrt(5)) / 2)
    transfer = transfer_coefficients(orbits, wave, length, impurities)
    coefficients, roots = baxter_roots(length, impurities, transfer)
    close(sum(1 / (root ** 2 + mp.mpf("0.25")) for root in roots), energy)
    close(mp.fprod((root + mp.j / 2) / (root - mp.j / 2) for root in roots), 1)
    record("Appendix C.2", "eq:noncommorbitmatrix", "eq:unpairedpolymatrix", "eq:unpairedroots")
    record("orbit dimension", len(orbits), "characteristic polynomial", sp.factor(characteristic))
    record("Hamiltonian and highest-weight product identities", "exact")
    record("energy", digits(mp.re(energy)), "positive odd charge", digits(charge_value))
    record("monic Baxter coefficients, constant first", *(digits(mp.re(x)) for x in coefficients))
    record("rapidities", *(digits(root) for root in roots))

    first, second = deformation(sp.Integer(1))
    generator = raising([first, second])
    letters = physical_letters(generator, sp.sqrt(2))
    raw_trace = sp.Matrix([[sp.simplify(matrix_word(letters, orbit[0])) for orbit in orbits]])
    weighted = sp.diag(*(len(orbit) for orbit in orbits)) * raw_trace.conjugate().T
    moment = (raw_trace * selector * weighted)[0]
    moment_squared = (raw_trace * squared * selector * weighted)[0]
    xi_plus = (93 + 23 * sp.sqrt(5)) / 2
    xi_minus = (93 - 23 * sp.sqrt(5)) / 2
    selection = xi_plus * (xi_plus ** 3 - 45 * xi_plus ** 2 + 621 * xi_plus - 2592)
    norm_squared = sp.simplify((moment_squared - xi_minus * moment) / (2 * (xi_plus - xi_minus) * selection))
    assert norm_squared == 1296 * (175 - 11 * sp.sqrt(5)) / 1501
    record("eq:unpairedexactoverlap", "projector moments", moment_squared, moment, "squared amplitude", norm_squared)
    return orbits, wave, mp.mpf(str(sp.sqrt(norm_squared).evalf(mp.mp.dps + 4)))


def noncommuting_checks(orbits, wave, unpaired_norm):
    record("eq:noncommnumeric", "epsilon", "direct", "closed", "closed minus ordered", "unpaired magnitude")
    for value in (sp.Integer(0), sp.Rational(1, 4), sp.Rational(1, 2), sp.Integer(1)):
        first, second = deformation(value)
        generator = to_mp(raising([first, second]))
        p = to_mp(first * first.T)
        q = to_mp(second.T * second)
        average = (p + q) / 4
        difference = (p - q) / 4
        length = 8
        cells = length // 2
        angle = 2 * mp.pi / (length - 1)
        a = mp.cos(angle / 2)
        tau = mp.sin(angle / 2) ** 2
        direct = a / 2 * mp.sqrt(mp.mpf(length - 1) / length) * two_impurity_trace(
            length, 1, physical_letters(generator, 2))
        common = (1 - tau) * trace(average ** cells)
        closed = common - 2 * a * tau * sum(
            mp.cos(angle * (2 * h - mp.mpf("0.5")))
            * trace(difference * average ** (h - 1) * difference * average ** (cells - h - 1))
            for h in range(1, cells))
        ordered = common + tau * trace(difference ** 2 * average ** (cells - 2))
        unpaired = abs(orbit_trace(orbits, wave, physical_letters(generator, mp.sqrt(2))))
        epsilon = mp.mpf(int(value.p)) / int(value.q)
        close(direct, closed)
        close(unpaired, epsilon ** 2 * unpaired_norm)
        close(closed - ordered, -a * tau * 18 * epsilon ** 2 / 64)
        record(value, *(digits(mp.re(result)) for result in (direct, closed, closed - ordered, unpaired)))

    p = sp.diag(1, 4)
    q = sp.Matrix([[1, 1], [1, 2]])
    split = [trace(left ** 2 + right ** 2 - left * right)
             for left, right in [(sp.Matrix([[2]]), sp.Matrix([[3]])), (p, q)]]
    combined = trace(sp.diag(2, p) ** 2 + sp.diag(3, q) ** 2 - sp.diag(2, p) * sp.diag(3, q))
    assert sum(split) == combined
    first, second = deformation(sp.Integer(1))
    fields = physical_letters(raising([sp.diag(sp.sqrt(2), first), sp.diag(sp.sqrt(3), second)]), 2)
    direct = sp.simplify(2 * (matrix_word(fields, (0, 0, 1, 1)) - matrix_word(fields, (0, 1, 0, 1)))
                         / sp.sqrt(3))
    assert sp.simplify(direct - combined / (2 * sp.sqrt(3))) == 0
    record("eq:splitfour", "common and complementary colour traces", *split, "combined", combined,
           "direct in units of C4/(r^4)", direct)
    record("")


def hs_squared(matrix):
    adjoint = matrix.conjugate().transpose()
    return trace(adjoint * matrix)


def root_two_by_two(matrix, identity, sqrt):
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    return (matrix + sqrt(determinant) * identity) / sqrt(trace(matrix) + 2 * sqrt(determinant))


def radial_checks(unpaired_norm):
    f0 = sp.diag(2, 1)
    g0 = sp.Matrix([[2, 1], [1, 2]])
    delta = g0 - f0
    s0 = root_two_by_two(2 * (f0 + g0), sp.eye(2), sp.sqrt)
    xi_norm = sp.simplify(hs_squared(commute(s0, delta)))
    assert sp.simplify(xi_norm - 32 / (14 + 4 * sp.sqrt(11))) == 0
    record("Appendices A and C.2", "eq:polecheck", "eq:unpairedradialtable")
    record("y", "relative commutator", "y^3 relative commutator", "y^6 unpaired amplitude")
    f0, g0, s0 = map(to_mp, (f0, g0, s0))
    identity = mp.eye(2)
    for y in (10, 100, 10000):
        f_metric = f0 + y * s0 + y ** 2 * identity
        g_metric = g0 + y * s0 + y ** 2 * identity
        s_metric = s0 + 2 * y * identity
        d_metric = s_metric * f_metric ** -1 * s_metric - 2 * identity
        d_root = root_two_by_two(d_metric, identity, mp.sqrt)
        d_inv = d_root ** -1
        p = d_root * f_metric ** -1 * d_root
        q = 4 * d_inv * g_metric ** -1 * d_inv
        commutator = commute(p, q)
        relative = mp.sqrt(hs_squared(commutator) / (hs_squared(p) * hs_squared(q)))
        lead = mp.mpf(2) / y ** 2
        normal_p, normal_q = p / lead, q / lead
        normal_bracket = commute(normal_p, normal_q)
        amplitude = (unpaired_norm / 72 * trace((normal_p + normal_q) * normal_bracket.transpose_conj()
                                                * normal_bracket))
        record(y, digits(mp.re(relative)), digits(mp.re(y ** 3 * relative)), digits(mp.re(y ** 6 * amplitude)))
    xi_value = mp.mpf(str(xi_norm.evalf(mp.mp.dps + 4)))
    record("y -> infinity", "scaled relative commutator", digits(3 * mp.sqrt(xi_value) / 2),
           "scaled unpaired amplitude", digits(unpaired_norm * xi_value / 4))
    record("")


def first_equal_cell(word, shift):
    shifted = rotate(word, shift)
    return next((index + 1 for index, (left, right) in enumerate(zip(shifted[::2], shifted[1::2]))
                 if left == right), 0)


def closed_walk_trace(word, squared_links):
    total = 0
    for initial in range(len(squared_links) + 1):
        height = initial
        term = 1
        for letter in reversed(word):
            following = height + (1 if letter == 0 else -1)
            if not 0 <= following <= len(squared_links):
                term = 0
                break
            if letter == 0:
                term *= squared_links[height]
            height = following
        if height == initial:
            total += term
    return total


def reflection_checks():
    record("Appendix B", "eq:colourorientation", "eq:orientationrank")
    p = sp.diag(1, 2)
    q = sp.diag(1, 3)
    alternate = sp.Matrix([[2, 1], [1, 2]])
    assert q.eigenvals() == alternate.eigenvals()
    ranks = [2 * sum(len((other - value * sp.eye(2)).col_join(p - diagonal * sp.eye(2)).nullspace())
                     for value in other.eigenvals() for diagonal in p.eigenvals()) for other in (q, alternate)]
    assert ranks == [4, 0]
    record("spectra", sorted(q.eigenvals()), "generic ranks", *ranks)
    record("eq:oddwordimages", "eq:noncommutingtrace")
    record("bond", "positive word", "equal cells", "negative word", "equal cells",
           "positive trace", "negative trace", "difference")
    first, second = deformation(sp.Integer(1))
    generator = raising([first, second])
    word = tuple(map(int, "0010010111"))
    differences = []
    for site in range(len(word)):
        plus, minus = triple_images(word, site)
        positive, negative = (matrix_word((generator, generator.T), entry) for entry in (plus, minus))
        differences.append(positive - negative)
        record(site + 1, word_text(plus), tuple(first_equal_cell(plus, shift) for shift in (0, 1)),
               word_text(minus), tuple(first_equal_cell(minus, shift) for shift in (0, 1)),
               positive, negative, positive - negative)
    assert differences == [0] * 8 + [109, -64]
    p = first * first.T
    q = second.T * second
    assert sum(differences) == -trace(p * commute(p, q) ** 2) == 45
    record("total odd-charge trace", sum(differences))
    record("eq:spin32triples", "eq:spin32odd")
    p0, p1, p2 = sp.symbols("p0 p1 p2", positive=True)
    word = tuple(map(int, "11011000"))
    differences = []
    for site in range(len(word)):
        plus, minus = triple_images(word, site)
        positive, negative = (closed_walk_trace(entry, (p0, p1, p2)) for entry in (plus, minus))
        differences.append(positive - negative)
        record(site + 1, word_text(plus), word_text(minus), positive, negative, sp.factor(positive - negative))
    obstruction = sp.factor(sum(differences))
    assert sp.expand(obstruction - 2 * p0 * p1 * p2 * (p2 - p0)) == 0
    record("total odd-charge trace", obstruction)
    record("")


def local_six(word, site):
    terms = Counter({swapped(word, site): 2})
    neighbor = (site + 1) % len(word)
    if word[site] == word[neighbor]:
        for digit in range(6):
            terms[replace(word, (site, neighbor), (digit, digit))] -= 1
    return terms


def six_hamiltonian_bond(word, site):
    terms = Counter({word: 2})
    terms.subtract(local_six(word, site))
    return terms


def six_charge_bond(word, site):
    terms = Counter()
    neighbor = (site + 1) % len(word)
    for first, second, sign in [(site, neighbor, 1), (neighbor, site, -1)]:
        for intermediate, coefficient in local_six(word, second).items():
            if coefficient:
                for final, entry in local_six(intermediate, first).items():
                    terms[final] += sign * coefficient * entry
    return terms


def spin_six_fields(spin):
    dimension = int(2 * spin + 1)
    raising_op = sp.zeros(dimension)
    for index in range(dimension - 1):
        weight = index - spin
        raising_op[index + 1, index] = sp.sqrt(spin * (spin + 1) - weight * (weight + 1))
    return physical_letters(raising_op, 2) + (sp.zeros(dimension),) * 4


def half_spin_checks():
    record("Appendix C.3", "eq:halfcheckmain", "eq:halfcheckmatrix", "eq:halfcheckgaudin")
    def tensor(pair):
        other = [site for site in range(4) if site not in pair]
        entries = defaultdict(lambda: 0)
        for digit, (first, second) in product(range(6), product((0, 2), repeat=2)):
            word = replace((digit,) * 4, other, (first, second))
            entries[word] += sp.I ** ((first == 2) + (second == 2)) / sp.Integer(2)
        return entries

    def summed(pairs):
        entries = defaultdict(lambda: 0)
        for pair in pairs:
            for word, coefficient in tensor(pair).items():
                entries[word] += coefficient
        return entries

    basis = [summed(((0, 1), (1, 2), (2, 3), (3, 0))), summed(((0, 2), (1, 3)))]

    def inner(left, right):
        return sp.simplify(sum(sp.conjugate(coefficient) * right.get(word, 0) for word, coefficient in left.items()))

    actions = []
    for vector in basis:
        image = defaultdict(lambda: 0)
        for word, coefficient in vector.items():
            for site in range(4):
                for final, scalar in six_hamiltonian_bond(word, site).items():
                    image[final] += coefficient * scalar
        actions.append(image)
    gram = sp.Matrix([[inner(left, right) for right in basis] for left in basis])
    projected = sp.Matrix([[inner(left, right) for right in actions] for left in basis])
    hamiltonian = gram.inv() * projected
    assert gram == sp.Matrix([[32, 8], [8, 12]])
    assert hamiltonian == sp.Matrix([[12, -2], [-8, 8]])
    for index, action in enumerate(actions):
        for word in set(action).union(*basis):
            assert sp.simplify(action.get(word, 0) - sum(
                hamiltonian[row, index] * basis[row].get(word, 0) for row in range(2))) == 0
    record("Hamiltonian", hamiltonian, "Gram", gram)
    fields = spin_six_fields(sp.Rational(1, 2))
    traces = [sp.simplify(sum(coefficient * matrix_word(fields, word) for word, coefficient in vector.items()))
              for vector in basis]
    assert traces == [sp.Rational(1, 2), 0]
    record("unnormalized field traces, p=1", *traces)
    ratio = sp.Matrix([[6, -2], [-2, 2]]).det() / sp.diag(5, 2).det()
    assert ratio == sp.Rational(4, 5)
    record("Gaudin ratio", ratio)
    for mode, energy in enumerate(sorted(hamiltonian.eigenvals(), key=lambda value: value.evalf()), 1):
        vector = sp.Matrix([1, 6 - energy / 2])
        assert (hamiltonian * vector - energy * vector).applyfunc(sp.simplify) == sp.zeros(2, 1)
        square_norm = sp.simplify((vector.T * gram * vector)[0])
        angle = mode * sp.pi / 5
        assert sp.simplify(energy - 16 * sp.sin(angle) ** 2) == 0
        assert sp.simplify(square_norm - 320 * sp.cos(angle) ** 2) == 0
        direct = sp.simplify(4 * (sp.Matrix([traces]) * vector)[0] / sp.sqrt(square_norm))
        nested = sp.Rational(1, 8) * sp.sqrt(ratio) / sp.cos(angle)
        assert sp.simplify(direct - nested) == 0
        record("mode", mode, "energy", energy, energy.evalf(24), "wave norm squared", square_norm,
               "direct and nested in units of C4 S/(r^4)", direct.evalf(24))
    record("")


def signed_six_orbit(representative):
    entries = {}
    for active in permutations(range(2)):
        for spectator in permutations(range(2, 6)):
            relabeling = active + spectator
            word = tuple(relabeling[letter] for letter in representative)
            for sign, seed in ((1, word), (-1, word[::-1])):
                for member in rotations(seed):
                    assert entries.get(member, sign) == sign
                    entries[member] = sign
    return entries


def canonical_six(word):
    def relabel(sequence):
        active = {}
        spectators = {}
        return tuple(active.setdefault(digit, len(active)) if digit < 2
                     else spectators.setdefault(digit, 2 + len(spectators)) for digit in sequence)

    return min(relabel(member) for seed in (word, word[::-1]) for member in rotations(seed))


def collect_word_action(word, bond_action):
    terms = Counter()
    for site in range(len(word)):
        terms.update(bond_action(word, site))
    return terms


def evaluate_word_row(row, action):
    return sum(coefficient * row.get(word, 0) for word, coefficient in action.items() if coefficient)


def six_scalar_checks():
    record("Appendix E", "eq:oddorbitpatterns", "eq:oddhamiltonianrows", "eq:oddchargeentries")
    relabelings = tuple(permutations(range(3)))
    pairings = set(permutations((0, 0, 1, 1, 2, 2)))
    patterns = set()
    for word in pairings:
        patterns.add(min(member for relabeling in relabelings
                         for seed in (word, word[::-1])
                         for member in rotations(tuple(relabeling[digit] for digit in seed))))
    assert list(map(word_text, sorted(patterns))) == ["001122", "001212", "001221", "010212", "012012"]
    identity = (0, 1, 2)
    transpositions = {(0, 2, 1), (1, 0, 2), (2, 1, 0)}
    expected_reversals = [transpositions, {(0, 2, 1)}, {identity, (2, 1, 0)},
                          {identity, (2, 1, 0)}, transpositions]
    for word, expected in zip(sorted(patterns), expected_reversals):
        reversals = [permutation for permutation in relabelings
                     if word[::-1] in rotations(tuple(permutation[digit] for digit in word))]
        assert set(reversals) == expected
        record("pattern", word_text(word), "reversal relabelings", *reversals)
    representatives = [tuple(map(int, word)) for word in ("001212", "020233")]
    odd_orbits = [signed_six_orbit(word) for word in representatives]
    sizes = [len(orbit) for orbit in odd_orbits]
    assert sizes == [96, 288] and not (odd_orbits[0].keys() & odd_orbits[1].keys())
    record("signed orbit sizes", *sizes)
    table = sp.zeros(2)
    for row, representative in enumerate(representatives):
        terms = [six_hamiltonian_bond(representative, site) for site in range(6)]
        entries = [tuple(evaluate_word_row(orbit, term) for orbit in odd_orbits) for term in terms]
        record(word_text(representative), *entries)
        for column in range(2):
            table[row, column] = sum(entry[column] for entry in entries)
    assert table == sp.Matrix([[11, 3], [1, 13]])
    record("odd Hamiltonian", table)

    def beta_rows(representative):
        result = defaultdict(lambda: [0] * 6)
        for site in range(6):
            for word, coefficient in six_charge_bond(representative, site).items():
                if coefficient:
                    result[canonical_six(word)][site] += coefficient
        return result

    active_beta, spectator_beta = map(beta_rows, representatives)
    zero_entries = (0,) * 6
    products = [0, 0]
    zero_products = {}
    nonzero_rows = 0
    for word in sorted(active_beta.keys() | spectator_beta.keys()):
        alpha = tuple(-evaluate_word_row(odd_orbits[0], six_charge_bond(word, site)) for site in range(6))
        beta_a = tuple(active_beta.get(word, zero_entries))
        beta_s = tuple(spectator_beta.get(word, zero_entries))
        g_a, g_s = sum(beta_a), sum(beta_s)
        if sum(alpha) and (g_a or g_s):
            nonzero_rows += 1
            record(word_text(word), alpha, beta_a, beta_s)
            products[0] -= sum(alpha) * g_a
            products[1] -= sum(alpha) * g_s
        if not sum(alpha) and g_s:
            zero_products[word_text(word)] = g_s
    assert nonzero_rows == 17
    assert products == [-448, -48]
    assert zero_products == dict(zip(
        ("002002", "002222", "002323", "020233", "022033", "222233", "223223", "223344", "223443"),
        (-2, 2, 4, -4, -2, -2, 2, -4, 4)))
    record("eq:oddzeroproduct", *zero_products.items())
    record("eq:oddchargeproduct", *products)
    record("eq:oddvectors", "eq:oddtraceoverlap")
    gram = sp.diag(*sizes)
    odd_trace = sp.Matrix([-2, 0])
    for energy in sorted(table.eigenvals()):
        other = trace(table) - energy
        vector = (table - other * sp.eye(2)) * odd_trace / (energy - other)
        norm_squared = (vector.T * gram * vector)[0]
        nu = 48 * energy - 80
        normalized_trace = sp.sqrt(norm_squared / (2 * nu))
        record("energy", energy, "odd projector (U,V)", tuple(vector), "squared norm", norm_squared,
               "squared charge", nu, "unit trace", normalized_trace)

    record("Appendix B and Appendix E", "eq:scalarodd", "eq:generalspinpole", "eq:signedorbittraces")
    representatives_a = [representatives[0], tuple(map(int, "110202"))]
    for spin in map(sp.Rational, ("0", "1/2", "1", "3/2", "2")):
        fields = spin_six_fields(spin)
        active_fields = fields[:2]
        signs = []
        for representative in representatives_a + [representatives[1]]:
            action = collect_word_action(representative, six_charge_bond)
            signs.append(sp.simplify(sum(coefficient * matrix_word(active_fields, word)
                                         for word, coefficient in action.items()
                                         if coefficient and max(word) < 2)))
        obstruction = sp.simplify(sum(hs_squared(commute(active_fields[index] ** 2, active_fields[1 - index]))
                                      for index in range(2)))
        casimir = spin * (spin + 1)
        assert obstruction == sp.Rational(2, 15) * (2 * spin + 1) * casimir * (4 * casimir - 3)
        assert signs[0] + signs[1] == obstruction and signs[2] == 0
        orbit_value = 48 * obstruction
        record("spin", spin, "two active representatives and spectator representative", *signs,
               "obstruction sum", obstruction, "signed orbit insertion", orbit_value)
    record("")


def radial_scalar_identities():
    record("Appendix A", "scalar Toda equations and folded tau polynomials")
    y, f0, g0, slope = sp.symbols("y F0 G0 S0", real=True)
    f = f0 + y * slope + y ** 2
    g = g0 + y * slope + y ** 2
    for tau, partner in ((f, g), (g, f)):
        difference = sp.expand(tau * sp.diff(tau, y, 2) - sp.diff(tau, y) ** 2 + 2 * partner)
        assert difference == 2 * (f0 + g0) - slope ** 2
    record("A2 bilinear identities with S0 squared = 2(F0+G0)", "exact")
    s, c = sp.symbols("s c", real=True)
    f = s ** 3 + c
    g = s * (s ** 3 - 2 * c)
    for tau, right in ((f, 3 * g), (g, 4 * f ** 2)):
        assert sp.expand(sp.diff(tau, s) ** 2 - tau * sp.diff(tau, s, 2) - right) == 0
    p = 3 * g / f ** 2
    q = 4 * f ** 2 / g ** 2
    assert sp.cancel(sp.diff(sp.diff(p, s) / p, s) - (2 * p - q)) == 0
    assert sp.cancel(sp.diff(sp.diff(q, s) / q, s) - (2 * q - 2 * p)) == 0
    epsilon = sp.Symbol("epsilon", real=True)
    running = sp.sqrt(sp.Rational(1, 4) + sp.Rational(3, 4) * (1 - 2 * epsilon) ** 3 / (1 + epsilon) ** 4)
    record("folded A3 Toda equations", "exact", "running parameter", sp.series(running, epsilon, 0, 3))
    record("")


def main():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python SYM1-numerics.py [results.txt]")
    target = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_suffix(".txt")
    record("Integrable reflection at logarithmic defects")
    record("Numerical and finite-word checks", "SymPy exact arithmetic", f"{mp.mp.dps}-digit working precision")
    record("")
    radial_scalar_identities()
    reflection_checks()
    eight_site_data = finite_bethe_checks()
    orbits, wave, unpaired_norm = unpaired_state()
    noncommuting_checks(orbits, wave, unpaired_norm)
    radial_checks(unpaired_norm)
    half_spin_checks()
    spin32_checks(eight_site_data)
    six_scalar_checks()
    record("All exact identities and numerical assertions passed.")
    target.write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
