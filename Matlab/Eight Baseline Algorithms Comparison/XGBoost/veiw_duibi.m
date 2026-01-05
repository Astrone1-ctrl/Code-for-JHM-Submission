function [   ] = veiw_duibi( confirm_out,simout,titlestr)


 [m1,n1]=size(simout);
 [m2,n2]=size(confirm_out);
  
 if m1*n1~=m2*n2
     error('两个向量数量不一致');
 end
 
 if m1~=m2
     simout=simout'; 
 end

k=1.5;
 
    figure; 
 
    plot(confirm_out,'b-','LineWidth',k);hold on;
    plot(simout,'r--','LineWidth',k);
    title(strcat(titlestr,'对比'));xlabel('样本序号');ylabel(' ');
    residuals =confirm_out-simout; 
    axis tight;


    grid on;hold off;
    legend('实际值','预测值');
    
    figure
    area(  abs(residuals)  );
    xlabel('样本序号');ylabel('绝对误差');   
     axis tight;
     grid  on

     figure
     ploterrhist(double(residuals))
     grid on

    figure; 
   
    residuals =confirm_out-simout; 
    y=abs( (residuals./confirm_out)*100 ); y(find(y >100))=100;
    plot(y,'b-','LineWidth',k);hold on;
    xlabel('样本序号');ylabel('误差百分比%');
    axis tight;
     grid on
end

