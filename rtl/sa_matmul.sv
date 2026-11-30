// sa_matmul: "call it like a function" wrapper around mini_tpu_top.
//
//   C[N][N] (FP32) = A[N][K] (BF16) x B[K][N] (BF16)
//
// Hand it whole matrices, raise req, and wait for c_valid. The wrapper does
// the per-cycle column/row streaming, the zero padding, and reassembles the
// drained rows into one flat C matrix.
//
// Handshake (valid/ready style):
//   - A call is accepted on any rising edge where req && ready.
//   - k_len (1..K) is latched with the call. Columns k >= k_len are fed as
//     zeros, and zero products are skipped by the PEs, so the result is
//     bit-exact to a k_len-long reduction. This lets one array do Q*K^T
//     (reduce over d_k) and P*V (reduce over the sequence tile) even when
//     the two lengths differ. Latency is the same for any k_len.
//   - c_valid pulses for one cycle exactly LATENCY cycles after the accept
//     edge. c_mat holds its value until rows of the next call start landing,
//     which is at least K + 2N cycles after the next accept.
//   - Holding req high gives back-to-back calls: ready comes back the cycle
//     after c_valid.
//
// Operand storage:
//   LATCH_OPERANDS = 1: a_mat/b_mat are captured on the accept edge, so the
//                       caller can change them right away. Costs
//                       2*N*K*16 flops (2048 for N=4, K=16).
//   LATCH_OPERANDS = 0: no copy. The caller must hold a_mat/b_mat stable
//                       while `feeding` is high (K cycles after accept).
//                       Use this when the operands already sit in registers
//                       or a buffer you control, e.g. on the ASIC.
//
// Flat layouts (row-major, same as the vector files):
//   a_mat: A[r][k] at bits 16*(r*K + k)
//   b_mat: B[k][c] at bits 16*(k*N + c)
//   c_mat: C[r][c] at bits 32*(r*N + c)
`timescale 1ns/1ps
module sa_matmul import sa_pkg::*; #(
    parameter bit LATCH_OPERANDS = 1'b1
) (
    input  logic clk,
    input  logic rst,      // active low, same pin convention as mini_tpu_top

    input  logic req,
    output logic ready,
    input  logic [$clog2(K+1)-1:0] k_len,
    input  logic [N*K*16-1:0] a_mat,
    input  logic [K*N*16-1:0] b_mat,

    output logic feeding,  // operands are being read (matters when LATCH_OPERANDS = 0)
    output logic [N*N*32-1:0] c_mat,
    output logic c_valid
);
    // accept edge -> c_valid: LOAD (K+N-1) + COMPUTE (N+1) + DRAIN (N) + output register (1)
    /* verilator lint_off UNUSEDPARAM */
    localparam int LATENCY = K + 3*N + 1;   // for reference and for the testbench
    /* verilator lint_on UNUSEDPARAM */
    localparam int KW      = $clog2(K+1);
    localparam int FW      = (K > 1) ? $clog2(K) : 1;

    // Same 2-flop release as the core's own synchronizers, so both sides
    // come out of reset on the same edge.
    logic rst_w;
    reset_sync u_rst_w (.clk(clk), .rst_in(rst), .rst_out(rst_w));

    // ------------------------------------------------------------ core
    logic                 core_start, core_busy, core_done;
    logic [N*16-1:0]      a_col, b_row;
    logic [N*32-1:0]      core_row;
    logic                 core_row_valid;
    logic [$clog2(N)-1:0] core_row_idx;

    mini_tpu_top u_core (
        .clk         (clk),
        .rst         (rst),
        .start       (core_start),
        .a_flat      (a_col),
        .b_flat      (b_row),
        .out_row     (core_row),
        .out_valid   (core_row_valid),
        .out_row_idx (core_row_idx),
        .busy        (core_busy),
        .done        (core_done)
    );

    // ------------------------------------------------------------ control
    // S_FEED : K cycles, one column of A / row of B per cycle (core LOAD, cycle_cnt 0..K-1)
    // S_WAIT : core finishes LOAD with zeros, then COMPUTE and DRAIN
    typedef enum logic [1:0] {S_IDLE, S_FEED, S_WAIT} state_t;
    state_t state;

    logic [FW-1:0] feed_cnt;
    logic [KW-1:0] k_len_q;
    logic          accept, last_row;

    assign ready      = (state == S_IDLE) && !core_busy;
    assign accept     = req && ready;
    assign core_start = accept;       // core samples start in IDLE, enters LOAD next cycle
    assign feeding    = (state == S_FEED);
    assign last_row   = core_row_valid && (core_row_idx == '0);   // rows drain N-1 down to 0

    always_ff @(posedge clk or negedge rst_w) begin
        if (!rst_w) begin
            state    <= S_IDLE;
            feed_cnt <= '0;
            k_len_q  <= '0;
            c_valid  <= 1'b0;
        end else begin
            c_valid <= last_row && (state == S_WAIT);
            case (state)
                S_IDLE: if (accept) begin
                    state    <= S_FEED;
                    feed_cnt <= '0;
                    k_len_q  <= k_len;
                end
                S_FEED: begin
                    feed_cnt <= feed_cnt + 1'b1;
                    if (feed_cnt == FW'(K-1)) state <= S_WAIT;
                end
                S_WAIT: if (last_row) state <= S_IDLE;
                default: state <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ operands
    logic [N*K*16-1:0] a_src;
    logic [K*N*16-1:0] b_src;

    generate
        if (LATCH_OPERANDS) begin : g_latch
            // data only, no reset needed (saves area on the ASIC)
            logic [N*K*16-1:0] a_q;
            logic [K*N*16-1:0] b_q;
            always_ff @(posedge clk) begin
                if (accept) begin
                    a_q <= a_mat;
                    b_q <= b_mat;
                end
            end
            assign a_src = a_q;
            assign b_src = b_q;
        end else begin : g_pass
            assign a_src = a_mat;
            assign b_src = b_mat;
        end
    endgenerate

    // Column feed_cnt of A and row feed_cnt of B. Zeros outside S_FEED and
    // past k_len, which is also what the core wants during the LOAD tail and
    // COMPUTE.
    logic col_live;
    assign col_live = (state == S_FEED) && (KW'(feed_cnt) < k_len_q);

    genvar i;
    generate
        for (i = 0; i < N; i++) begin : g_feed
            assign a_col[16*i +: 16] = col_live ? a_src[16*(i*K + int'(feed_cnt)) +: 16] : 16'h0000;
            assign b_row[16*i +: 16] = col_live ? b_src[16*(int'(feed_cnt)*N + i) +: 16] : 16'h0000;
        end
    endgenerate

    // ------------------------------------------------------------ result
    // One FP32 row per cycle comes out of the core during drain. Store it in
    // its slot; c_mat is the flat view of that storage.
    logic [31:0] c_q [N][N];

    always_ff @(posedge clk) begin
        if (core_row_valid)
            for (int c = 0; c < N; c++)
                c_q[core_row_idx][c] <= core_row[32*c +: 32];
    end

    genvar r, c;
    generate
        for (r = 0; r < N; r++) begin : g_pack_r
            for (c = 0; c < N; c++) begin : g_pack_c
                assign c_mat[32*(r*N + c) +: 32] = c_q[r][c];
            end
        end
    endgenerate

    // ------------------------------------------------------------ checks (sim only)
`ifndef SYNTHESIS
    initial begin
        if (K < 1 || N < 2) $fatal(1, "sa_matmul: need K >= 1 and N >= 2 (got N=%0d K=%0d)", N, K);
    end
    always @(posedge clk) begin
        if (accept && (k_len > KW'(K)))
            $error("sa_matmul: k_len=%0d is larger than K=%0d, extra columns ignored", k_len, K);
    end
`endif
endmodule