// Tasks drive only core ports. No hierarchical reads or writes are used.
task step;
 input integer command,address,operation;
 input [191:0] data;
 begin
  @(negedge clk);cmd=command;addr=address;sfu_op=operation;host_data=data;
  @(posedge clk);#1;
 end
endtask
task idle;
 input integer count;
 integer t;
 begin for(t=0;t<count;t=t+1)step(0,0,0,0);end
endtask
task reset_core;
 begin
  @(negedge clk);reset=1;cmd=0;act_signed=0;
  idle(3);@(negedge clk);reset=0;idle(3);
 end
endtask
task load_weight;
 input integer base;
 integer j;
 begin
  for(j=0;j<8;j=j+1)step(1,1024+j,0,weights[base+7-j]);
  for(j=0;j<8;j=j+1)step(2,1024+j,0,0);
  idle(2);
  for(j=0;j<8;j=j+1)step(3,0,0,0);
  idle(18);weight_loads=weight_loads+1;
 end
endtask
task run_pass;
 input integer activation_base,output_base,positions,signed_mode;
 integer start,j,size;
 begin
  act_signed=signed_mode;passes=passes+1;
  for(start=0;start<positions;start=start+32)begin
   size=(positions-start<32)?positions-start:32;
   for(j=0;j<size;j=j+1)step(1,j,0,activations[activation_base+start+j]);
   for(j=0;j<size;j=j+1)step(2,j,0,0);
   idle(2);
   for(j=0;j<size;j=j+1)step(4,0,0,0);
   idle(20);
   for(j=0;j<size;j=j+1)begin
    if(!ofifo_valid)$fatal(1,"OFIFO empty before output %0d",start+j);
    step(5,2048+start+j,0,0);
   end
   if(ofifo_valid)$fatal(1,"Unexpected extra OFIFO word");
   for(j=0;j<size;j=j+1)begin
    step(6,2048+start+j,1,0);
    step(6,output_base+start+j,2,0);
    idle(1);step(7,output_base+start+j,0,0);
   end
  end
 end
endtask
task compare_output;
 input integer memory_base,golden_base,count;
 integer j;
 begin
  for(j=0;j<count;j=j+1)begin
   step(8,memory_base+j,0,0);
   if(read_data!==expected[golden_base+j])begin
    if(errors<5)$display("Mismatch pos=%0d got=%048h expected=%048h",j,read_data,expected[golden_base+j]);
    errors=errors+1;
   end
   comparisons=comparisons+8;
  end
 end
endtask
