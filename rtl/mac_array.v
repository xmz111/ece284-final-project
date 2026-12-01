`timescale 1ns/1ps
module mac_array #(parameter ROWS=8,COLS=8,BW=4,PW=24)(
 input clk,reset,load,act_signed,
 input [ROWS*BW-1:0] in_w,
 input [ROWS-1:0] valid_w,
 output [COLS*PW-1:0] out_s,
 output [COLS-1:0] valid_s
);
 wire [BW-1:0] east[0:ROWS-1][0:COLS];
 wire [PW-1:0] south[0:ROWS][0:COLS-1];
 wire valid[0:ROWS-1][0:COLS];
 genvar r,c;
 generate
 for(c=0;c<COLS;c=c+1)begin:boundary
  assign south[0][c]=0;
  assign out_s[c*PW+:PW]=south[ROWS][c];
  assign valid_s[c]=valid[ROWS-1][c+1];
 end
 for(r=0;r<ROWS;r=r+1)begin:rows
  assign east[r][0]=in_w[r*BW+:BW];assign valid[r][0]=valid_w[r];
  for(c=0;c<COLS;c=c+1)begin:cols
   mac_tile #(.BW(BW),.PW(PW)) pe(.clk(clk),.reset(reset),.load(load),
    .act_signed(act_signed),.valid_w(valid[r][c]),.in_w(east[r][c]),
    .in_n(south[r][c]),.out_e(east[r][c+1]),.out_s(south[r+1][c]),
    .valid_e(valid[r][c+1]));
  end
 end
 endgenerate
endmodule
