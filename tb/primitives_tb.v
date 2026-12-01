`timescale 1ns/1ps
module primitives_tb;
 reg [3:0] a,b;reg mode;reg signed [23:0] c;
 wire signed [23:0] result;
 mac m(.a(a),.b(b),.act_signed(mode),.c(c),.out(result));
 reg clk=0,reset=1,push=0,pop=0;reg [15:0] din=0;
 wire [15:0] dout;wire full,empty;
 fifo #(.WIDTH(16)) f(.clk(clk),.reset(reset),.push(push),.pop(pop),
  .din(din),.dout(dout),.full(full),.empty(empty));
 always #5 clk=~clk;
 integer ai,bi,mi,ci,ax,bx,want,checks=0,j,seed=284,dummy;
 integer queue[0:4095],head=0,tail=0,count=0,take,put;
 task cycle;
  input integer push_value,pop_value,data_value;
  begin
   @(negedge clk);push=push_value;pop=pop_value;din=data_value;
   take=pop_value&&(count>0);put=push_value&&((count<64)||take);
   if(take)begin
    if(dout!==queue[head][15:0])$fatal(1,"FIFO ordering error");
    head=head+1;
   end
   if(put)begin queue[tail]=data_value&65535;tail=tail+1;end
   count=count+put-take;
   @(posedge clk);#1;
   if(full!==(count==64)||empty!==(count==0))$fatal(1,"FIFO flag error");
   checks=checks+1;
  end
 endtask
 initial begin
  for(mi=0;mi<2;mi=mi+1)for(ai=0;ai<16;ai=ai+1)
   for(bi=0;bi<16;bi=bi+1)for(ci=0;ci<5;ci=ci+1)begin
    mode=mi;a=ai;b=bi;
    case(ci)0:c=-100000;1:c=-1;2:c=0;3:c=1;4:c=100000;endcase
    ax=(mi&&ai>=8)?ai-16:ai;bx=bi>=8?bi-16:bi;want=ax*bx+c;
    #1;if(result!==want[23:0])$fatal(1,"MAC mismatch");checks=checks+1;
   end
  @(negedge clk);reset=0;
  for(j=0;j<64;j=j+1)cycle(1,0,j);
  for(j=0;j<32;j=j+1)cycle(1,0,1000+j);
  for(j=0;j<128;j=j+1)cycle(1,1,2000+j);
  for(j=0;j<72;j=j+1)cycle(0,1,0);
  dummy=$urandom(seed);
  for(j=0;j<1000;j=j+1)cycle($urandom_range(0,1),$urandom_range(0,1),$urandom_range(0,65535));
  while(count>0)cycle(0,1,0);
  $display("PRIMITIVES errors=0 checks=%0d mac_cases=2560",checks);$finish;
 end
endmodule
