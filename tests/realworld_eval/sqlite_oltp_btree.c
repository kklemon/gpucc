#include "eval_common.h"
#include "sqlite3.h"

static int exec_sql(sqlite3 *db, const char *sql) {
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
    if (rc != SQLITE_OK) {
        if (err) {
            fprintf(stderr, "sqlite_oltp error: %s\n", err);
            sqlite3_free(err);
        }
        return -1;
    }
    return 0;
}

static int run_oltp_batch(
    sqlite3 *db,
    sqlite3_stmt *st_ins,
    sqlite3_stmt *st_sel,
    sqlite3_stmt *st_upd,
    sqlite3_stmt *st_del,
    int batch_id,
    int *next_id,
    uint64_t *rng,
    uint64_t *digest
) {
    if (exec_sql(db, "BEGIN;") != 0) return -1;

    /* 1. 200 prepared INSERTs */
    for (int i = 0; i < 200; i++) {
        uint64_t r = eval_xorshift64(rng);
        int id = (*next_id)++;
        int branch = (int)(r & 63u);
        int acct = (int)((r >> 6) % 50000u);
        int bal = 1000 + (int)((r >> 22) % 90000u);
        char tag[32];
        snprintf(tag, sizeof(tag), "b%02d_a%05d", branch, acct);

        sqlite3_reset(st_ins);
        sqlite3_bind_int(st_ins, 1, id);
        sqlite3_bind_int(st_ins, 2, branch);
        sqlite3_bind_int(st_ins, 3, acct);
        sqlite3_bind_int(st_ins, 4, bal);
        sqlite3_bind_text(st_ins, 5, tag, -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st_ins) != SQLITE_DONE) return -2;
    }

    /* 2. 400 composite-index range SELECTs */
    uint64_t batch_sum = 0;
    for (int i = 0; i < 400; i++) {
        uint64_t r = eval_xorshift64(rng);
        int branch = (int)(r & 63u);
        int lo = (int)((r >> 6) % 45000u);
        int hi = lo + 2500;
        sqlite3_reset(st_sel);
        sqlite3_bind_int(st_sel, 1, branch);
        sqlite3_bind_int(st_sel, 2, lo);
        sqlite3_bind_int(st_sel, 3, hi);
        while (sqlite3_step(st_sel) == SQLITE_ROW) {
            batch_sum += (uint64_t)sqlite3_column_int64(st_sel, 0);
            batch_sum ^= (uint64_t)sqlite3_column_int64(st_sel, 1) * 31u;
        }
    }

    /* 3. 200 indexed UPDATEs */
    for (int i = 0; i < 200; i++) {
        uint64_t r = eval_xorshift64(rng);
        int target_id = 1 + (int)(r % (uint64_t)(*next_id - 1));
        int delta = ((int)(r >> 16) & 255) - 128;
        sqlite3_reset(st_upd);
        sqlite3_bind_int(st_upd, 1, delta);
        sqlite3_bind_int(st_upd, 2, target_id);
        if (sqlite3_step(st_upd) != SQLITE_DONE) return -3;
    }

    /* 4. 100 DELETEs (B-tree page splits/merges) */
    int del_base = batch_id * 100 + 1;
    for (int i = 0; i < 100; i++) {
        sqlite3_reset(st_del);
        sqlite3_bind_int(st_del, 1, del_base + i);
        if (sqlite3_step(st_del) != SQLITE_DONE) return -4;
    }

    if (exec_sql(db, "COMMIT;") != 0) return -5;
    *digest = eval_digest_u64(*digest, batch_sum);
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int batches = eval_scale_iters(80, scale);

    sqlite3 *db = NULL;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) return 2;

    if (exec_sql(db,
        "PRAGMA synchronous=OFF;"
        "PRAGMA journal_mode=MEMORY;"
        "PRAGMA temp_store=MEMORY;"
        "CREATE TABLE accounts("
        "  id INTEGER PRIMARY KEY,"
        "  branch INTEGER NOT NULL,"
        "  acct_no INTEGER NOT NULL,"
        "  balance INTEGER NOT NULL,"
        "  tag TEXT NOT NULL"
        ");"
        "CREATE INDEX idx_branch_acct ON accounts(branch, acct_no);"
    ) != 0) return 3;

    sqlite3_stmt *st_ins = NULL, *st_sel = NULL, *st_upd = NULL, *st_del = NULL;
    if (sqlite3_prepare_v2(db, "INSERT INTO accounts VALUES(?,?,?,?,?);", -1, &st_ins, NULL) != SQLITE_OK) return 4;
    if (sqlite3_prepare_v2(db, "SELECT id, balance FROM accounts WHERE branch=? AND acct_no BETWEEN ? AND ? LIMIT 8;", -1, &st_sel, NULL) != SQLITE_OK) return 5;
    if (sqlite3_prepare_v2(db, "UPDATE accounts SET balance = balance + ? WHERE id = ?;", -1, &st_upd, NULL) != SQLITE_OK) return 6;
    if (sqlite3_prepare_v2(db, "DELETE FROM accounts WHERE id = ?;", -1, &st_del, NULL) != SQLITE_OK) return 7;

    /* Seed initial 4,000 rows BEFORE timing */
    uint64_t rng = 0x55aa1234f00dcafeULL;
    int next_id = 1;
    if (exec_sql(db, "BEGIN;") != 0) return 8;
    for (int i = 0; i < 4000; i++) {
        uint64_t r = eval_xorshift64(&rng);
        int branch = (int)(r & 63u);
        int acct = (int)((r >> 6) % 50000u);
        int bal = 5000 + (int)((r >> 22) % 90000u);
        char tag[32];
        snprintf(tag, sizeof(tag), "init_%02d_%05d", branch, acct);
        sqlite3_reset(st_ins);
        sqlite3_bind_int(st_ins, 1, next_id++);
        sqlite3_bind_int(st_ins, 2, branch);
        sqlite3_bind_int(st_ins, 3, acct);
        sqlite3_bind_int(st_ins, 4, bal);
        sqlite3_bind_text(st_ins, 5, tag, -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st_ins) != SQLITE_DONE) return 9;
    }
    if (exec_sql(db, "COMMIT;") != 0) return 10;

    /* Warm-up batch */
    uint64_t warm_digest = EVAL_FNV_OFFSET;
    if (run_oltp_batch(db, st_ins, st_sel, st_upd, st_del, 0, &next_id, &rng, &warm_digest) != 0) return 11;

    /* Steady-state timed OLTP workload */
    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int b = 1; b <= batches; b++) {
        if (run_oltp_batch(db, st_ins, st_sel, st_upd, st_del, b, &next_id, &rng, &digest) != 0) return 12;
    }
    /* Final aggregate verification inside timed phase */
    sqlite3_stmt *st_chk = NULL;
    if (sqlite3_prepare_v2(db, "SELECT COUNT(*), SUM(balance) FROM accounts;", -1, &st_chk, NULL) != SQLITE_OK) return 13;
    if (sqlite3_step(st_chk) == SQLITE_ROW) {
        digest = eval_digest_u64(digest, (uint64_t)sqlite3_column_int64(st_chk, 0));
        digest = eval_digest_u64(digest, (uint64_t)sqlite3_column_int64(st_chk, 1));
    }
    sqlite3_finalize(st_chk);
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* 900 SQL statements per batch -> Mops/s */
    double total_mops = (900.0 * (double)batches) / 1e6;
    double mops_s = total_mops / (kernel_ms / 1000.0);

    eval_print_result("sqlite_oltp_btree", kernel_ms, mops_s, "Mops/s", digest);

    sqlite3_finalize(st_ins);
    sqlite3_finalize(st_sel);
    sqlite3_finalize(st_upd);
    sqlite3_finalize(st_del);
    sqlite3_close(db);
    return 0;
}
