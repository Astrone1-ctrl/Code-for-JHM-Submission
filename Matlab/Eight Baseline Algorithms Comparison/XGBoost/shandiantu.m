function [R,R2] = shandiantu( confirmout,simout )




  out1=confirmout; out2=simout;
  tmp= corrcoef(out1,out2);
  R=tmp(2,1); 
  
  xs=out1;
  ys=out2;
  if size(xs,1)==1
     xs=xs';  
  end
 if size(ys,1)==1
    ys=ys'; 
 end

  xs=[ones(size(xs,1),1),xs];
  r= regress(ys,xs);
  k=r(2);
  b=r(1);

  figure;
  plot(xs(:,2),ys,'b*');hold on;
  xlabel('Targeted');
  ylabel('Predicted');
  title('MSE, RMSE, MAE, MBE');
  xmin=min(min([out1 out2]));
  xmax=max(max([out1 out2]));
  axis([xmin xmax xmin xmax]);
  x1=min(out1);x2=max(out1);
  y1=k*x1+b;
  y2=k*x2+b;
  plot([x1 x2],[y1 y2],'r');
  if b >0
  str=sprintf('y=%4.4f*x%4.4f',k,b);
  end
    if b <0
  str=sprintf('y=%4.4f*x%4.4f',k,b);
    end
   if b ==0
  str=sprintf('y=%4.4f*x',k);
    end
  
  x=(xmax+xmin)/2;
  y=x;
  y=y-(x-xmin)/3;
 
  text(x,y,str);
  

R2=1-sum( (out1-out2).^2   ) / sum(   (out1-mean(out1)).^2       );
  str=sprintf('R方=%4.4f\n相关系数r=%4.4f',R2,R);
    y=y-(x-xmin)/4;
  text(x,y,str);
grid on
  
end

