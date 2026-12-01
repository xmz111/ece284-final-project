`timescale 1ns/1ps
// Decode the supplied course template's 34-bit instruction into core commands.
// SRAM addresses and load/execute/L0/OFIFO fields retain their original meaning.
// sfu_op explicitly selects copy/add/ReLU; unused IFIFO bits must remain zero.
// This adapter is a simulation entry point, outside the mapped corelet.
module core_template_adapter #(parameter bw=4, col=8, row=8, psum_bw=24)(
 input clk, reset, input [33:0] inst,
 input [bw*row-1:0] D_xmem, input [2:0] sfu_op,
 output ofifo_valid, output [col*psum_bw-1:0] sfp_out,
 output overflow
);
 reg [3:0] command;
 reg [11:0] address;
 wire l0_ready;
 wire [col*psum_bw-1:0] host_data={{(col*psum_bw-bw*row){1'b0}},D_xmem};
 always @* begin
  command=0; address=0;
  if(!inst[19]&&!inst[18]) begin command=1; address={1'b0,inst[17:7]}; end
  else if(!inst[19]&&inst[18]&&inst[2]) begin command=2; address={1'b0,inst[17:7]}; end
  else if(inst[0]&&inst[3]) command=3;
  else if(inst[1]&&inst[3]) command=4;
  else if(!inst[32]&&!inst[31]) begin
   command=inst[6]?5:7; address={1'b0,inst[30:20]};
  end else if(!inst[32]&&inst[31]) begin
   command=inst[33]?6:8; address={1'b0,inst[30:20]};
  end
 end
 core #(.ROWS(row),.COLS(col),.BW(bw),.PW(psum_bw)) core_instance(
  .clk(clk),.reset(reset),.cmd(command),.addr(address),.host_data(host_data),
  .sfu_op(sfu_op),.act_signed(1'b0),.read_data(sfp_out),
  .ofifo_valid(ofifo_valid),.l0_ready(l0_ready),.overflow(overflow));
endmodule
