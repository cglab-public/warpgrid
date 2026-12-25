static void test_hy4_flash_batch_row_plan_maps_each_row_to_its_slot() {
    const std::vector<int32_t> toks = {11, 21, 22, 23, 31, 32};
    const std::vector<int32_t> slots = {3, 0, 5};
    const std::vector<int32_t> pos = {100, 7, 2046};
    const std::vector<int32_t> lens = {1, 3, 2};
    const auto p = ink::hy4_flash_batch::make_row_plan(toks.data(), slots.data(), pos.data(), lens.data(), 3, 8, 4096);
    EXPECT_EQ(p.n_rows, 6);
    EXPECT_EQ(p.max_end(), 2048);
    EXPECT_TRUE(p.tokens == toks);
    EXPECT_TRUE((p.row_pos == std::vector<int32_t>{100, 7, 8, 9, 2046, 2047}));
    EXPECT_TRUE((p.row_slot == std::vector<int32_t>{3, 0, 0, 0, 5, 5}));
    EXPECT_TRUE((p.seq_off == std::vector<int32_t>{0, 1, 4}));

    const auto d = ink::hy4_flash_batch::make_row_plan(toks.data(), slots.data(), pos.data(), nullptr, 3, 8, 4096);
    EXPECT_EQ(d.n_rows, 3);
    EXPECT_TRUE((d.row_pos == std::vector<int32_t>{100, 7, 2046}));
}

static void test_hy4_flash_batch_row_plan_rejects_aliased_and_out_of_range_rows() {
    const std::vector<int32_t> toks = {1, 2, 3, 4};
    auto rejects = [&](std::vector<int32_t> slots, std::vector<int32_t> pos, std::vector<int32_t> lens) {
        try {
            (void)ink::hy4_flash_batch::make_row_plan(toks.data(), slots.data(), pos.data(), lens.data(), 2, 4, 64);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    EXPECT_TRUE(!rejects({0, 1}, {0, 62}, {2, 2}));
    EXPECT_TRUE(rejects({1, 1}, {0, 5}, {1, 1}));
    EXPECT_TRUE(rejects({0, 4}, {0, 5}, {1, 1}));
    EXPECT_TRUE(rejects({-1, 1}, {0, 5}, {1, 1}));
    EXPECT_TRUE(rejects({0, 1}, {0, 63}, {2, 2}));
    EXPECT_TRUE(rejects({0, 1}, {-1, 5}, {1, 1}));
    EXPECT_TRUE(rejects({0, 1}, {0, 5}, {1, 0}));
}

static void test_hy4_flash_batch_partition_respects_row_budget() {
    using Groups = std::vector<std::pair<int, int>>;
    EXPECT_TRUE((ink::hy4_flash_batch::partition_rows(nullptr, 8, 16) == Groups{{0, 8}}));
    EXPECT_TRUE((ink::hy4_flash_batch::partition_rows(nullptr, 17, 16) == Groups{{0, 16}, {16, 17}}));
    const std::vector<int32_t> lens = {6, 6, 6, 4, 8};
    EXPECT_TRUE((ink::hy4_flash_batch::partition_rows(lens.data(), 5, 16) == Groups{{0, 2}, {2, 4}, {4, 5}}));
    EXPECT_TRUE(ink::hy4_flash_batch::partition_rows(nullptr, 0, 16).empty());
}

static void test_hy4_flash_batch_tp_wire_round_trip() {
    const std::vector<int32_t> toks = {9, 8, 7};
    const std::vector<int32_t> slots = {2, 0};
    const std::vector<int32_t> pos = {40, 5};
    const std::vector<int32_t> lens = {1, 2};
    auto w = ink::hy4_flash_batch::pack_wire(toks.data(), slots.data(), pos.data(), lens.data(), 2);
    const auto v = ink::hy4_flash_batch::unpack_wire(w, 2);
    EXPECT_TRUE(std::equal(slots.begin(), slots.end(), v.slots));
    EXPECT_TRUE(std::equal(pos.begin(), pos.end(), v.positions));
    EXPECT_TRUE(std::equal(lens.begin(), lens.end(), v.lens));
    EXPECT_TRUE(std::equal(toks.begin(), toks.end(), v.tokens));
    w.pop_back();
    bool threw = false;
    try {
        (void)ink::hy4_flash_batch::unpack_wire(w, 2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

static void test_hy4_flash_batch_engram_hashes_use_only_own_slot_history() {
    const std::vector<int32_t> token_map = {10, 20, 30, 40, 50, 60};
    const std::vector<int64_t> mults = {62749575316035LL, 30426722171175LL, 18574837598557LL};
    const std::vector<int64_t> primes = {97, 101, 103, 107};
    const std::vector<int64_t> offsets = {0, 97, 198, 301};
    ink::hy4_flash_batch::EngramHashSpec spec;
    spec.token_map = token_map.data();
    spec.vocab_size = 6;
    spec.pad_mapped_id = 60;
    spec.pad_id = 5;
    spec.multipliers = mults.data();
    spec.primes = primes.data();
    spec.offsets = offsets.data();
    spec.max_ngram = 3;
    spec.heads_per_ngram = 2;

    const std::vector<std::vector<int32_t>> seqs = {{1, 2, 4, 3, 0}, {4}, {0, 0, 1, 2, 3, 4, 1}};
    std::vector<int32_t> scratch;
    for (const auto& s : seqs) {
        std::vector<int32_t> full(s.size() * 4u);
        ink::hy4_flash_ref::compute_engram_hashes_seq(
            s.data(), static_cast<int>(s.size()), token_map.data(), 6, 60, 5,
            mults.data(), primes.data(), offsets.data(), 3, 2, full.data());
        std::vector<int32_t> history;
        for (int t = 0; t < static_cast<int>(s.size()); ++t) {
            ink::hy4_flash_batch::record_tokens(history, &s[static_cast<size_t>(t)], 1, t, 5);
            std::vector<int32_t> row(4, -7);
            ink::hy4_flash_batch::engram_row_hashes(history, t, 1, spec, scratch, row.data());
            EXPECT_TRUE(std::equal(row.begin(), row.end(), full.begin() + t * 4));
        }
    }
    std::vector<int32_t> gap;
    const int32_t tok = 3;
    ink::hy4_flash_batch::record_tokens(gap, &tok, 1, 2, 5);
    EXPECT_TRUE((gap == std::vector<int32_t>{5, 5, 3}));
}

static void test_hy4_flash_batch_accepted_prefix() {
    const std::vector<int32_t> in = {1, 5, 6, 7};
    EXPECT_EQ(ink::hy4_flash_batch::accepted_prefix(in.data(), std::vector<int32_t>{5, 6, 7, 9}.data(), 4), 3);
    EXPECT_EQ(ink::hy4_flash_batch::accepted_prefix(in.data(), std::vector<int32_t>{5, 0, 7, 9}.data(), 4), 1);
    EXPECT_EQ(ink::hy4_flash_batch::accepted_prefix(in.data(), std::vector<int32_t>{0, 6, 7, 9}.data(), 4), 0);
    EXPECT_EQ(ink::hy4_flash_batch::accepted_prefix(in.data(), in.data(), 1), 0);
}

static void test_hy4_flash_batch_packed_draft_k_fits_one_pass() {
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(1, 5), 5);
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(2, 5), 5);
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(4, 5), 3);
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(8, 5), 1);
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(9, 5), 0);
    EXPECT_EQ(ink::hy4_flash_batch::packed_draft_k(4, 0), 0);
    for (int B = 1; B <= 16; ++B) {
        const int k = ink::hy4_flash_batch::packed_draft_k(B, 7);
        EXPECT_TRUE(k == 0 || B * (k + 1) <= ink::hy4_flash_batch::kMaxRows);
    }
}

/** Counts batched draft calls and writes `slot * 100 + step` drafts. */
struct Hy4BatchDraftProbe {
    int batch_calls = 0;
    bool enabled = true;
    bool drafts_all_slots_together() const { return enabled; }
    void draft_tokens_batch(
        const int32_t*, const int32_t*, const int32_t* slots, int B, int k, int32_t* out,
        const ink::DFlash2SelectParams* = nullptr, ink::DraftTokenDist* = nullptr) {
        ++batch_calls;
        for (int i = 0; i < B * k; ++i) out[i] = slots[i / k] * 100 + i % k;
    }
};

/** Offers batched drafting without opting in to it. */
struct Hy4SequentialDraftProbe {
    int batch_calls = 0;
    void draft_tokens_batch(const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*) { ++batch_calls; }
};

static void test_hy4_flash_batch_server_drafts_all_slots_in_one_call() {
    const std::vector<int32_t> anchors = {7, 8, 9};
    const std::vector<int32_t> pos = {1, 2, 3};
    const std::vector<int32_t> slots = {4, 0, 2};
    std::vector<int32_t> out(6, -1);
    Hy4BatchDraftProbe model;
    EXPECT_TRUE(ink::try_draft_tokens_batch_compat(model, anchors.data(), pos.data(), slots.data(), 3, 2, out.data()));
    EXPECT_EQ(model.batch_calls, 1);
    EXPECT_TRUE((out == std::vector<int32_t>{400, 401, 0, 1, 200, 201}));
    EXPECT_TRUE(!ink::try_draft_tokens_batch_compat(model, anchors.data(), pos.data(), slots.data(), 3, 0, out.data()));
    model.enabled = false;
    EXPECT_TRUE(!ink::try_draft_tokens_batch_compat(model, anchors.data(), pos.data(), slots.data(), 3, 2, out.data()));
    EXPECT_EQ(model.batch_calls, 1);
    Hy4SequentialDraftProbe other;
    EXPECT_TRUE(!ink::try_draft_tokens_batch_compat(other, anchors.data(), pos.data(), slots.data(), 3, 2, out.data()));
    EXPECT_EQ(other.batch_calls, 0);
}
